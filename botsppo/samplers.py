from __future__ import annotations
import numpy as np
from scipy.stats import qmc

def sample_random(n: int, dim: int = 10, seed: int | None = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((n, dim))

def sample_lhs(n: int, dim: int = 10, seed: int | None = 123) -> np.ndarray:
    sampler = qmc.LatinHypercube(d=dim, seed=seed)
    return sampler.random(n)

def sample_sobol(n: int, dim: int = 10, seed: int | None = 123) -> np.ndarray:
    m = int(np.ceil(np.log2(n)))
    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    X = sampler.random_base2(m=m)
    return X[:n]
