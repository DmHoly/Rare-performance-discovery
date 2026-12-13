"""Synthetic fabrication. Only Observation crosses the optimizer boundary."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

D, K, N = 24, 10, 50
CELLS = tuple(product(("aligned", "hidden"), ("strong", "weak"), ("low", "high")))
XY = np.array(list(product(np.linspace(-1, 1, 10), np.linspace(-1, 1, 5))))
SPATIAL = np.linalg.cholesky(
    np.exp(-cdist(XY, XY, "sqeuclidean") / 0.35) + 1e-6 * np.eye(N)
)


@dataclass(frozen=True)
class Observation:
    recipe: np.ndarray
    performance: np.ndarray
    sites: np.ndarray
    metrics: np.ndarray
    weights: np.ndarray


def measure(r, y, readings, rng, targeted):
    if targeted:
        order = np.argsort(y)
        sites = np.concatenate(
            [
                rng.choice(group, count, replace=False)
                for group, count in ((order[:5], 2), (order[5:-5], 6), (order[-5:], 2))
            ]
        )
        weights = np.repeat([2.5, 40 / 6, 2.5], [2, 6, 2])
    else:
        sites = rng.choice(N, 10, replace=False)
        weights = np.full(10, 5.0)
    return Observation(r.copy(), y, sites, readings[sites], weights)


class World:
    def __init__(self, seed, cell):
        if cell not in CELLS:
            raise ValueError(cell)
        self.seed = seed
        mechanism, control, noise = cell
        rng = np.random.default_rng([seed, 1])
        self.a, self.b = rng.normal(size=(2, D, K)) / np.sqrt(D)
        self.target = rng.uniform(-0.7, 0.7, K)
        self.mix = rng.normal(size=(K, K)) / np.sqrt(K)
        self.control = 1.0 if control == "strong" else 0.1
        self.noise = 0.09 if noise == "low" else 0.28
        self.aligned = mechanism == "aligned"

    def nominal(self, r):
        z = r @ self.a + 0.5 * np.sin(2 * r @ self.b)
        z[..., 0] *= self.control
        return z

    def disturbances(self, rng, size):
        local = 0.65 * (SPATIAL @ rng.normal(size=(size, N, K)) @ self.mix)
        local += 0.35 * rng.normal(size=(size, N, K))
        m = 0.55 * local + 0.35 * rng.normal(size=(size, 1, K))
        return m, rng.random(size=(size, N)), self.noise * rng.normal(size=(size, N))

    def response(self, state, uniform, noise):
        # The switch has no smooth main effect. Metrics 8 and 9 are nuisance.
        z = state[..., 1:8] - self.target[1:8]
        base = 1 / (1 + np.mean(z * z, axis=-1) + 0.125 * (z[..., 0] + z[..., 1]) ** 2)
        chance = 0.06
        if self.aligned:
            chance = 0.85 / (1 + np.exp(-5 * (state[..., 0] - 1.15)))
        return base + 0.45 * (uniform < chance) + noise

    def fabricate(self, r, index, targeted):
        rng = np.random.default_rng([self.seed, 2, index])
        offsets, u, noise = self.disturbances(rng, 1)
        m = self.nominal(r) + offsets[0]
        y = self.response(m, u[0], noise[0]) + rng.normal(0, 0.05, N)
        readings = m + rng.normal(0, 0.15, m.shape)
        return measure(r, y, readings, rng, targeted)


class Bank:
    """Common random numbers across recipes. Never passed to a policy."""

    def __init__(self, world, stream, size):
        self.world = world
        self.draws = world.disturbances(
            np.random.default_rng([world.seed, stream]), size
        )
        self.cache = {}

    def score(self, r):
        key = r.tobytes()
        if key not in self.cache:
            m, u, noise = self.draws
            y = self.world.response(self.world.nominal(r) + m, u, noise)
            ordered = np.sort(y, axis=1)
            self.cache[key] = (
                ordered[:, 24:26].mean(),
                (0.98 * ordered[:, 48] + 0.02 * ordered[:, 49]).mean(),
            )
        return self.cache[key]
