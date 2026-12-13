"""Policies see observed wafers only. All arms use the same direct GP selector."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from .world import D, K, N

PAIRS = np.array(list(combinations(range(D), 2)))
DOE = 80
BATCH = 4


@dataclass(frozen=True)
class Arm:
    mode: str
    adaptive: bool = False
    targeted: bool = True


ARMS = {
    "bo": Arm("bo"),
    "metric_bo": Arm("metric"),
    "gradient": Arm("gradient"),
    "shuffled": Arm("shuffled"),
    "hero": Arm("hero"),
    "uniform": Arm("hero", targeted=False),
    "bo_repeat": Arm("bo", True),
    "gradient_repeat": Arm("gradient", True),
    "hero_repeat": Arm("hero", True),
}


def initial(seed):
    distinct = np.random.default_rng([seed, 3]).uniform(-1, 1, (64, D))
    return np.vstack([distinct, distinct[:16]])


def kernel(x, y, length=3.0):
    d = np.sqrt(5) * cdist(x, y) / length
    return (1 + d + d * d / 3) * np.exp(-d)


def contrasts(obs, random):
    # Precompute within-wafer normal equations and a matched placebo once.
    w = obs.weights / N
    center = w @ obs.metrics
    delta = obs.metrics - center
    y = obs.performance[obs.sites]
    top = y >= np.sort(obs.performance)[-5]
    placebo = random.permutation(top)
    return (
        center,
        delta.T @ (w[:, None] * delta),
        (w * (y - w @ y)) @ delta,
        top @ delta,
        placebo @ delta,
        top.sum(),
    )


class Model:
    def __init__(self, x, y):
        self.x, self.y = x, y
        self.scale = max(y.std(), 1.0e-6)
        replicate_noise = np.mean((y[:16] - y[64:80]) ** 2) / 2
        self.nugget = np.clip(
            replicate_noise / max(self.scale**2 - replicate_noise, 1.0e-8), 0.05, 3.0
        )
        self.k = kernel(x, x)
        self.L = cho_factor(self.k + self.nugget * np.eye(len(x)), lower=True)
        self.alpha = cho_solve(self.L, (y - y.mean()) / self.scale)
        self.mu = self.k @ self.alpha
        self.best = int(self.mu.argmax())

    def solve(self, k):
        return solve_triangular(self.L[0], k, lower=True, check_finite=False)

    def repeat(self):
        # Compare distinct contenders: expected reduction in uncertainty of
        # their difference from one noisy repeat of either contender.
        i = self.best
        choices = np.flatnonzero(np.any(self.x != self.x[i], axis=1))
        if not len(choices):
            return None
        j = choices[self.mu[choices].argmax()]
        v = self.solve(self.k[:, [i, j]])
        cov = self.k[np.ix_([i, j], [i, j])] - v.T @ v
        diff = cov[0] - cov[1]
        variance = max(diff[0] - diff[1], 1.0e-12)
        reduction = diff**2 / (cov.diagonal() + self.nugget)
        if (
            self.mu[i] - self.mu[j] < np.sqrt(variance)
            and reduction.max() > 0.05 * variance
        ):
            return self.x[[i, j][reduction.argmax()]]
        return None

    def physical(self, stats, mode):
        means, gram, rhs, heroes, fake, count = map(np.asarray, zip(*stats))
        i = self.best
        r = self.x[i]
        # Nonlinear kernel ridge map with analytic local Jacobian.
        center = means.mean(axis=0)
        beta = cho_solve(self.L, means - center)
        fitted = self.k @ beta
        distance = np.mean((fitted - fitted[i]) ** 2, axis=1)
        w = np.exp(-distance / (2 * 0.7**2))
        covariance = np.einsum("i,ijk->jk", w, gram) / w.sum() + 0.03 * np.eye(K)
        grad = np.linalg.solve(covariance, w @ rhs / w.sum())
        if mode in ("hero", "shuffled"):
            # Tilt toward recurring top-decile states; whiten correlated metrics.
            signature = (
                w @ (fake if mode == "shuffled" else heroes) / max(w @ count, 1.0)
            )
            grad += 0.18 * np.linalg.solve(covariance, signature)
        d = np.sqrt(5) * np.linalg.norm(self.x - r, axis=1) / 3.0
        jac = (self.x - r).T @ ((5 / 27 * (1 + d) * np.exp(-d))[:, None] * beta)
        projected = jac @ grad
        directions = np.zeros((len(PAIRS), D))
        directions[np.arange(len(PAIRS))[:, None], PAIRS] = projected[PAIRS]
        directions /= np.maximum(
            np.linalg.norm(directions, axis=1, keepdims=True), 1.0e-12
        )
        candidates = np.clip(
            r + np.vstack([0.25 * directions, 0.75 * directions]), -1, 1
        )
        rank = (candidates - r) @ projected
        rank[cdist(candidates, self.x).min(axis=1) < 1.0e-7] = -np.inf
        shortlist = candidates[np.argsort(rank)[-16:]]
        cross = kernel(self.x, shortlist)
        gain = (cross.T @ beta - fitted[i]) @ grad
        # GP uncertainty of a difference, not absolute level.
        v = self.solve(cross - self.k[:, i, None])
        sd = np.sqrt(np.maximum(2 - 2 * cross[i] - (v * v).sum(axis=0), 0.0))
        score = gain - 0.12 * sd * np.linalg.norm(grad)
        score[cdist(shortlist, self.x).min(axis=1) < 1.0e-7] = -np.inf
        return shortlist[score.argmax()] if score.max() > 0 else None

    def batch(self, arm, stats, rng):
        out = []
        repeat = self.repeat() if arm.adaptive else None
        if repeat is not None:
            out.append(repeat)
        physical = None
        if arm.mode in ("gradient", "hero", "shuffled"):
            physical = self.physical(stats, arm.mode)
            if physical is not None:
                out.append(physical)
        # Shared local two-knob pool, independent of the number of reserved slots.
        size = 256
        ids = np.argsort(self.mu)[-8:]
        c = self.x[rng.choice(ids, size)].copy()
        pairs = PAIRS[rng.integers(len(PAIRS), size=size)]
        a = rng.uniform(0, 2 * np.pi, size)
        step = rng.choice([0.25, 0.5, 1.0, 2.0], size)
        c[np.arange(size)[:, None], pairs] += step[:, None] * np.stack(
            [np.sin(a), np.cos(a)], 1
        )
        c = np.clip(c, -1, 1)
        c = c[cdist(c, self.x).min(axis=1) > 1.0e-7]
        cov = kernel
        L, alpha, best = self.L, self.alpha, self.mu.max()
        if arm.mode == "metric":
            means = np.stack([s[0] for s in stats])
            beta = cho_solve(self.L, means - means.mean(axis=0))

            def cov(u, v):
                m1, m2 = (kernel(t, self.x) @ beta for t in (u, v))
                return 0.5 * kernel(u, v) + 0.5 * kernel(m1, m2, 1.5)

            k = cov(self.x, self.x)
            L = cho_factor(k + self.nugget * np.eye(len(k)), lower=True)
            alpha = cho_solve(L, (self.y - self.y.mean()) / self.scale)
            best = (k @ alpha).max()
        cross = cov(self.x, c)
        v = solve_triangular(L[0], cross, lower=True)
        mean = cross.T @ alpha
        var = 1 - (v * v).sum(axis=0)
        while len(out) < BATCH:
            conditional = var
            if out:
                p = np.stack(out)
                vp = solve_triangular(L[0], cov(self.x, p), lower=True)
                cp = cov(c, p) - v.T @ vp
                vv = cov(p, p) - vp.T @ vp + self.nugget * np.eye(len(p))
                conditional = var - (cp * np.linalg.solve(vv, cp.T).T).sum(axis=1)
            sd = np.sqrt(np.maximum(conditional, 1.0e-10))
            z = (mean - best) / sd
            ei = (mean - best) * ndtr(z) + sd * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
            if out:
                sep = cdist(c, p).min(axis=1)
                ei[sep < (0.15 if sep.max() >= 0.15 else 1.0e-7)] = -np.inf
            if not np.isfinite(ei).any():
                raise RuntimeError("BO candidate pool exhausted")
            out.append(c[ei.argmax()])
        return np.stack(out), int(repeat is not None), int(physical is not None)
