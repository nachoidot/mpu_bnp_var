from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from src.utils.sampling import mvn_logpdf


def stick_breaking_weights_from_counts(counts: np.ndarray, alpha: float, rng: np.random.Generator):
    K = len(counts)
    v = np.empty(K)
    for k in range(K - 1):
        tail = counts[k + 1 :].sum()
        v[k] = rng.beta(1.0 + counts[k], alpha + tail)
    v[K - 1] = 1.0
    pi = np.empty(K)
    remain = 1.0
    for k in range(K):
        pi[k] = v[k] * remain
        remain *= 1.0 - v[k]
    return v, pi / pi.sum()


def update_alpha(counts: np.ndarray, alpha: float, a0: float, b0: float, rng: np.random.Generator) -> float:
    m = np.count_nonzero(counts)
    T = int(counts.sum())
    if m == 0 or T == 0:
        return rng.gamma(a0, 1.0 / b0)
    eta = rng.beta(alpha + 1.0, T)
    pi_eta = (a0 + m - 1.0) / (T * (b0 - np.log(eta)) + a0 + m - 1.0)
    if rng.uniform() < pi_eta:
        return rng.gamma(a0 + m, 1.0 / (b0 - np.log(eta)))
    return rng.gamma(a0 + m - 1.0, 1.0 / (b0 - np.log(eta)))


def sample_regime_assignments(Y: np.ndarray, X: np.ndarray, B_pool: np.ndarray, Sigma_pool: np.ndarray,
                            pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    T = Y.shape[0]
    Kc = B_pool.shape[0]
    z = np.empty(T, dtype=np.int64)
    logpi = np.log(pi + 1e-16)

    for t in range(T):
        ll = np.empty(Kc)
        for k in range(Kc):
            resid = Y[t] - X[t] @ B_pool[k]
            ll[k] = mvn_logpdf(resid, Sigma_pool[k]) + logpi[k]
        ll -= ll.max()
        p = np.exp(ll - logsumexp(ll))
        z[t] = rng.choice(Kc, p=p / p.sum())
    return z
