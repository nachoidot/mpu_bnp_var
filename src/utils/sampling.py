from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import invwishart
from scipy.linalg import LinAlgError


def safe_cholesky(mat: np.ndarray, jitter=1e-10, max_tries=8) -> np.ndarray:
    m = np.asarray(mat, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError("safe_cholesky expects a square matrix.")
    s = m.copy()
    for _ in range(max_tries):
        try:
            return cholesky(s, lower=True)
        except np.linalg.LinAlgError:
            s = s + np.eye(s.shape[0]) * jitter
            jitter *= 10
    # Last resort: symmetrize + tiny ridge
    eigvals, eigvecs = np.linalg.eigh((s + s.T) / 2)
    eigvals = np.maximum(eigvals, np.finfo(float).eps)
    s_pos = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return cholesky(s_pos + 1e-8 * np.eye(s.shape[0]), lower=True)


def sample_matrix_normal(mean: np.ndarray, row_cov: np.ndarray, col_cov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mean = np.asarray(mean)
    Lr = safe_cholesky(row_cov)
    Lc = safe_cholesky(col_cov)
    z = rng.standard_normal(size=mean.shape)
    return mean + Lr @ z @ Lc.T


def invwishart_draw(df: float, scale: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    S = np.asarray(scale, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError("invwishart_draw expects square scale matrix.")
    jitter = 1e-10
    S = (S + S.T) / 2.0
    for _ in range(8):
        try:
            return invwishart.rvs(df=df, scale=S + jitter * np.eye(S.shape[0]), random_state=rng)
        except LinAlgError:
            jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals = np.maximum(eigvals, np.finfo(float).eps)
    S = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return invwishart.rvs(df=df, scale=S + 1e-8 * np.eye(S.shape[0]), random_state=rng)


def mvn_logpdf(x: np.ndarray, cov: np.ndarray) -> float:
    """Log p(x|0, cov)."""
    x = np.asarray(x, dtype=float)
    k = x.size
    L = safe_cholesky(cov)
    y = solve_triangular(L, x, lower=True)
    q = np.dot(y, y)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (k * np.log(2.0 * np.pi) + logdet + q)
