from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap_config import load_config
from src.utils.var_design import build_var_design, coef_blocks_from_B
from src.utils.priors import default_niw_prior, niw_posterior
from src.utils.sampling import sample_matrix_normal, invwishart_draw, mvn_logpdf
from src.utils.dpm_utils import update_alpha, stick_breaking_weights_from_counts

config = load_config()


def _load_clean_data(path: str) -> pd.DataFrame:
    p = Path(path)
    parq = p
    csv = p.with_suffix(".csv")
    if parq.exists():
        try:
            return pd.read_parquet(parq).sort_index()
        except Exception:
            pass
    if csv.exists():
        return pd.read_csv(csv, index_col="date", parse_dates=True).sort_index()
    raise FileNotFoundError(f"Cannot read cleaned data from {path}")


def run_dpm_coeff(df: pd.DataFrame, p: int, Kmax: int, n_iter: int, burnin: int, thin: int, seed: int,
                  a_alpha: float, b_alpha: float, baseline_path: str | None):
    y, x, dates, reg_names = build_var_design(df, config.VAR_COLUMNS, p)
    T, K = y.shape
    M = x.shape[1]

    prior = default_niw_prior(K=K, M=M)

    if baseline_path is not None:
        try:
            base = np.load(baseline_path, allow_pickle=True)
            B0 = base["B_draws"].mean(axis=0)
            S0 = base["Sigma_draws"].mean(axis=0)
        except FileNotFoundError:
            B0 = None
            S0 = None
    else:
        B0 = None
        S0 = None

    if B0 is None:
        B0 = prior.B0
    if S0 is None:
        S0 = np.cov(y, rowvar=False)

    rng = np.random.default_rng(seed)
    B_pool = np.repeat(B0[None, :, :], Kmax, axis=0)
    Sigma_pool = np.repeat(S0[None, :, :], Kmax, axis=0)

    # initialize z to spread assignments across regimes (prevents early single-cluster collapse
    # in small samples and avoids degenerate all-regime states)
    z = np.arange(T) % Kmax

    alpha = 1.0
    _, pi = stick_breaking_weights_from_counts(np.bincount(z, minlength=Kmax), alpha, rng)

    saved_B = []
    saved_S = []
    saved_z = []
    saved_pi = []
    saved_alpha = []
    saved_ll = []

    for it in range(n_iter):
        # allocation
        logpi = np.log(pi + 1e-16)
        z_new = np.empty_like(z)
        for t in range(T):
            ll = np.empty(Kmax)
            for k in range(Kmax):
                resid = y[t] - x[t] @ B_pool[k]
                ll[k] = mvn_logpdf(resid, Sigma_pool[k]) + logpi[k]
            ll -= ll.max()
            p_k = np.exp(ll - np.log(np.sum(np.exp(ll))))
            p_k = p_k / p_k.sum()
            z_new[t] = rng.choice(Kmax, p=p_k)
        z = z_new

        # update clusters
        counts = np.bincount(z, minlength=Kmax)
        for k in range(Kmax):
            idx = np.where(z == k)[0]
            if idx.size >= 1:
                Bk_post, Vk_post, nu_k, Sk = niw_posterior(y[idx], x[idx], prior)
                Sigma_pool[k] = invwishart_draw(nu_k, Sk, rng)
                B_pool[k] = sample_matrix_normal(Bk_post, Vk_post, Sigma_pool[k], rng)
            else:
                # keep but jitter if needed
                Sigma_pool[k] = invwishart_draw(prior.nu0, prior.S0, rng)
                B_pool[k] = sample_matrix_normal(prior.B0, prior.V0, Sigma_pool[k], rng)

        alpha = update_alpha(counts.astype(float), alpha=alpha, a0=a_alpha, b0=b_alpha, rng=rng)
        _, pi = stick_breaking_weights_from_counts(counts.astype(float), alpha, rng)

        if it >= burnin and (it - burnin) % thin == 0:
            saved_B.append(B_pool.copy())
            saved_S.append(Sigma_pool.copy())
            saved_z.append(z.copy())
            saved_pi.append(pi.copy())
            saved_alpha.append(alpha)

            ll = 0.0
            for t in range(T):
                resid = y[t] - x[t] @ B_pool[z[t]]
                ll += mvn_logpdf(resid, Sigma_pool[z[t]])
            saved_ll.append(ll)

    out = {
        "B_draws": np.array(saved_B),
        "Sigma_draws": np.array(saved_S),
        "z_draws": np.array(saved_z),
        "pi_draws": np.array(saved_pi),
        "alpha_draws": np.array(saved_alpha),
        "loglik": np.array(saved_ll),
        "dates_eff": np.array(dates, dtype="datetime64[ns]"),
        "regressor_names": np.array(reg_names, dtype=object),
    }
    np.savez_compressed(config.POSTERIOR_DIR / "dpm_coeff_var.npz", **out)
    print(f"saved -> {config.POSTERIOR_DIR / 'dpm_coeff_var.npz'}")
    return out


def main(input_path: str, baseline_path: str | None, p: int, kmax: int, n_iter: int, burnin: int, thin: int,
         seed: int, a_alpha: float, b_alpha: float):
    df = _load_clean_data(input_path)[config.VAR_COLUMNS].dropna()
    run_dpm_coeff(df, p, kmax, n_iter, burnin, thin, seed, a_alpha, b_alpha, baseline_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPM-coefficient VAR")
    parser.add_argument("--input", default=str(config.CLEAN_DIR / "var_monthly.parquet"))
    parser.add_argument("--baseline", default=str(config.POSTERIOR_DIR / "baseline_bvar.npz"))
    parser.add_argument("--p", type=int, default=config.P_LAGS)
    parser.add_argument("--kmax", type=int, default=config.DPMK_MAX)
    parser.add_argument("--n-iter", type=int, default=config.DPM_COEFF_N_ITER)
    parser.add_argument("--burnin", type=int, default=config.DPM_COEFF_BURNIN)
    parser.add_argument("--thin", type=int, default=config.DPM_COEFF_THIN)
    parser.add_argument("--seed", type=int, default=config.DPM_COEFF_SEED)
    parser.add_argument("--alpha-a", type=float, default=config.DPM_ALPHA_A)
    parser.add_argument("--alpha-b", type=float, default=config.DPM_ALPHA_B)
    args = parser.parse_args()
    main(args.input, args.baseline, args.p, args.kmax, args.n_iter, args.burnin, args.thin, args.seed, args.alpha_a, args.alpha_b)
