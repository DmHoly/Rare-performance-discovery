"""Translate one real measured device signature into a two-knob recipe."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve
from scipy.spatial.distance import cdist

from rpd_v6.policy import PAIRS, kernel
from rpd_v6.world import K, N

ARMS = ("metric_bo", "gradient", "inverse", "placebo", "gated")
TRI = np.triu_indices(K)


@dataclass
class Target:
    wafer: int
    position: int
    state: np.ndarray
    support: float


@dataclass
class Proposal:
    target: Target
    recipe: np.ndarray
    fraction: float
    support: float


def features(z):
    return np.concatenate([z, z[..., TRI[0]] * z[..., TRI[1]]], axis=-1)


def choose_target(obs, fitted, best, placebo, rng):
    """Score each hero with a quadratic model trained on the opposite wafer fold."""
    m = np.stack([o.metrics for o in obs])
    y = np.stack([o.performance[o.sites] for o in obs])
    w = np.stack([o.weights for o in obs]) / N
    top = y >= np.array([np.partition(o.performance, -5)[-5] for o in obs])[:, None]
    rows, sites = np.where(top)
    if not len(rows):
        return None
    # In this DOE the 16 repeats have a 64-row offset. Keep any later
    # duplicates together as well, even if a different campaign is supplied.
    folds = {}
    fold = np.array(
        [folds.setdefault(o.recipe.tobytes(), i % 2) for i, o in enumerate(obs)]
    )
    if len(set(fold)) < 2:
        return None
    support = np.zeros(len(rows))
    for k in range(2):
        train = fold != k
        ids = fold[rows] == k
        x = features(m[train].reshape(-1, K))
        p = y[train].ravel()
        weight = w[train].ravel()
        xm = weight @ x / weight.sum()
        x -= xm
        coef = np.linalg.solve(
            x.T @ (x * weight[:, None]) + 2 * np.eye(x.shape[1]), x.T @ (weight * p)
        )
        states = m[rows[ids], sites[ids]]
        support[ids] = (features(states) - features(fitted[best])) @ coef
    # Prefer independently supported, high-scoring states close enough to reach.
    distance = np.mean((m[rows, sites] - fitted[best]) ** 2, axis=1)
    merit = support + 0.12 * (y[rows, sites] - np.median(y)) - 0.08 * distance
    j = int(merit.argmax())
    i = int(rows[j])
    # Negative control preserves the chosen wafer but substitutes a nonhero.
    site = int(rng.choice(np.flatnonzero(~top[i]))) if placebo else int(sites[j])
    return Target(i, int(obs[i].sites[site]), m[i, site].copy(), float(support[j]))


def reconstruct(model, obs, stats, reserved, rng, placebo=False):
    """Minimize full-vector target error with box and two-coordinate constraints."""
    means = np.stack([s[0] for s in stats])
    center = means.mean(axis=0)
    beta = cho_solve(model.L, means - center)
    fitted = center + model.k @ beta
    i = model.best
    r = model.x[i]
    target = choose_target(obs, fitted, i, placebo, rng)
    if target is None:
        return None
    error = target.state - fitted[i]
    initial = error @ error
    if initial < 1.0e-10:
        return None
    d = np.sqrt(5) * np.linalg.norm(model.x - r, axis=1) / 3.0
    jac = (model.x - r).T @ ((5 / 27 * (1 + d) * np.exp(-d))[:, None] * beta)
    # Damped, two-dimensional least squares for every pair.
    j = jac[PAIRS]
    normal = j @ j.transpose(0, 2, 1) + 0.035 * np.eye(2)
    shift = np.linalg.solve(normal, (j @ error)[..., None])[..., 0]
    shift /= np.maximum(1.0, np.linalg.norm(shift, axis=1, keepdims=True) / 1.5)
    delta = np.zeros((len(PAIRS), len(r)))
    delta[np.arange(len(PAIRS))[:, None], PAIRS] = shift
    proposals = np.clip(r + delta, -1, 1)
    loss = np.sum(((proposals - r) @ jac - error) ** 2, axis=1)
    shortlist = proposals[np.argsort(loss)[:24]]
    options = np.vstack([r + f * (shortlist - r) for f in (0.35, 0.7, 1.0)])
    valid = (cdist(options, model.x).min(1) > 1.0e-7) & (
        cdist(options, reserved).min(1) >= 0.15
    )
    options = options[valid]
    if not len(options):
        return None
    cross = kernel(model.x, options)
    predicted = center + cross.T @ beta
    dist2 = np.sum((predicted - target.state) ** 2, axis=1)
    v = model.solve(cross - model.k[:, i, None])
    variance = np.maximum(2 - 2 * cross[i] - (v * v).sum(0), 0.0)
    risk = dist2 + 0.25 * variance + 0.015 * np.sum((options - r) ** 2, axis=1)
    k = int(risk.argmin())
    if risk[k] >= initial:
        return None
    return Proposal(
        target, options[k], float(1 - dist2[k] / initial), float(target.support)
    )


def propose(arm, model, obs, stats, reserved, rng):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "metric_bo":
        return None, None
    if arm == "gradient":
        q = model.physical(stats, "gradient")
        if q is None or np.linalg.norm(reserved - q, axis=1).min() < 0.15:
            return None, None
        return q, None
    p = reconstruct(model, obs, stats, reserved, rng, placebo=arm == "placebo")
    if p is None or (arm == "gated" and (p.support < 0.03 or p.fraction < 0.15)):
        return None, None
    return p.recipe, p
