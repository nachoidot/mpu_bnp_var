from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from src.utils.sampling import mvn_logpdf


@dataclass
class NIWPrior:
    B0: np.ndarray
    V0: np.ndarray
    nu0: float
    S0: np.ndarray


def default_niw_prior(K: int, M: int, lam: float = 10.0) -> NIWPrior:
    B0 = np.zeros((M, K))
    V0 = (lam ** 2) * np.eye(M)
    nu0 = K + 2
    S0 = np.eye(K)
    return NIWPrior(B0=B0, V0=V0, nu0=nu0, S0=S0)


def niw_posterior(Y: np.ndarray, X: np.ndarray, prior: NIWPrior):
    XTy = X.T @ Y
    XtX = X.T @ X
    invV0 = np.linalg.inv(prior.V0)

    invVn = invV0 + XtX
    Vn = np.linalg.inv(invVn)
    Bn = Vn @ (invV0 @ prior.B0 + XTy)
    Kn = prior.B0.T @ invV0 @ prior.B0
    Sn = prior.S0 + Y.T @ Y + Kn - Bn.T @ invVn @ Bn
    nun = prior.nu0 + Y.shape[0]
    return Bn, Vn, nun, Sn


def evaluate_component_loglik(y_t: np.ndarray, x_t: np.ndarray, Bk: np.ndarray, sigma: np.ndarray) -> float:
    mu = x_t @ Bk
    return mvn_logpdf(y_t - mu, sigma)
