from __future__ import annotations

import numpy as np

from src.utils.var_design import coef_blocks_from_B


def irf_from_var(y_coefs, Sigma, shock_idx=2, horizon=48):
    """Compute structural IRF by Cholesky identification."""
    K = Sigma.shape[0]
    A = y_coefs
    if Sigma.shape[0] != K or Sigma.shape[1] != K:
        raise ValueError("Sigma must be KxK")

    P = np.linalg.cholesky(Sigma)
    shock = np.zeros(K)
    shock[shock_idx] = 1.0
    u0 = P @ shock

    # companion form
    p = len(A)
    if p < 1:
        raise ValueError("Need at least one lag.")

    comp = np.zeros((K * p, K * p))
    comp[:K, :] = np.hstack(A)
    if p > 1:
        comp[K:, : K * (p - 1)] = np.eye(K * (p - 1))

    state = np.zeros(K * p)
    state[:K] = u0

    irf = np.zeros((horizon + 1, K))
    irf[0] = state[:K]
    for h in range(1, horizon + 1):
        state = comp @ state
        irf[h] = state[:K]

    return irf


def draw_irf_paths(B_draws, Sigma_draws, p, shock_idx=2, horizon=48):
    draws = B_draws.shape[0]
    K = B_draws.shape[2]
    out = np.zeros((draws, horizon + 1, K))
    for i in range(draws):
        A = coef_blocks_from_B(B_draws[i], p, K)
        out[i] = irf_from_var(A, Sigma_draws[i], shock_idx=shock_idx, horizon=horizon)
    return out


def quantile_band(arr, q=(0.05, 0.16, 0.5, 0.84, 0.95)):
    return np.quantile(arr, q=q, axis=0)
