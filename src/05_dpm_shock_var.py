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
from src.utils.var_design import build_var_design
from src.utils.priors import default_niw_prior
from src.utils.sampling import invwishart_draw, mvn_logpdf
from src.utils.dpm_utils import update_alpha, stick_breaking_weights_from_counts

config = load_config()


def _load_clean_data(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.exists():
        try:
            return pd.read_parquet(p).sort_index()
        except Exception:
            csv = p.with_suffix(".csv")
            if csv.exists():
                return pd.read_csv(csv, index_col="date", parse_dates=True).sort_index()
            raise
    if p.suffix == ".parquet":
        csv = p.with_suffix(".csv")
        if csv.exists():
            return pd.read_csv(csv, index_col="date", parse_dates=True).sort_index()
    raise FileNotFoundError(f"Cannot read cleaned data from {path}")


def _read_baseline_B(df: pd.DataFrame, baseline_path: str | None):
    if baseline_path is None or not baseline_path:
        y, x, _, _ = build_var_design(df, config.VAR_COLUMNS, config.P_LAGS)
        return np.linalg.lstsq(x, y, rcond=None)[0]

    obj = np.load(baseline_path, allow_pickle=True)
    return obj["B_draws"].mean(axis=0)


def run_dpm_shock(y: np.ndarray, x: np.ndarray, B_fixed: np.ndarray, Kmax: int, n_iter: int,
                 burnin: int, thin: int, seed: int, a_alpha: float, b_alpha: float):
    rng = np.random.default_rng(seed)
    resid = y - x @ B_fixed
    T, K = y.shape

    prior = default_niw_prior(K=K, M=1)
    alpha = 1.0
    Sigma = np.repeat((np.cov(resid, rowvar=False) + 1e-8 * np.eye(K))[None, :, :], Kmax, axis=0)
    z = rng.integers(0, Kmax, size=T)
    _, pi = stick_breaking_weights_from_counts(np.bincount(z, minlength=Kmax).astype(float), alpha, rng)

    saved_S = []
    saved_z = []
    saved_pi = []
    saved_alpha = []
    saved_ll = []

    for it in range(n_iter):
        logpi = np.log(pi + 1e-16)
        z_new = np.empty_like(z)
        for t in range(T):
            ll = np.empty(Kmax)
            for k in range(Kmax):
                ll[k] = mvn_logpdf(resid[t], Sigma[k]) + logpi[k]
            ll -= ll.max()
            p = np.exp(ll - np.log(np.sum(np.exp(ll))))
            z_new[t] = rng.choice(Kmax, p=p / p.sum())
        z = z_new

        counts = np.bincount(z, minlength=Kmax)
        for k in range(Kmax):
            idx = np.where(z == k)[0]
            if idx.size >= 1:
                Uk = resid[idx]
                Sn = prior.S0 + Uk.T @ Uk
                nu = prior.nu0 + idx.size
                Sigma[k] = invwishart_draw(nu, Sn, rng)
            else:
                Sigma[k] = invwishart_draw(prior.nu0, prior.S0, rng)

        alpha = update_alpha(counts.astype(float), alpha, a_alpha, b_alpha, rng)
        _, pi = stick_breaking_weights_from_counts(counts.astype(float), alpha, rng)

        if it >= burnin and (it - burnin) % thin == 0:
            saved_S.append(Sigma.copy())
            saved_z.append(z.copy())
            saved_pi.append(pi.copy())
            saved_alpha.append(alpha)
            ll = 0.0
            for t in range(T):
                ll += mvn_logpdf(resid[t], Sigma[z[t]])
            saved_ll.append(ll)

    out = {
        "Sigma_draws": np.array(saved_S),
        "z_draws": np.array(saved_z),
        "pi_draws": np.array(saved_pi),
        "alpha_draws": np.array(saved_alpha),
        "loglik": np.array(saved_ll),
    }
    np.savez_compressed(config.POSTERIOR_DIR / "dpm_shock_var.npz", **out)
    print(f"saved -> {config.POSTERIOR_DIR / 'dpm_shock_var.npz'}")
    return out


def main(input_path: str, baseline_path: str | None, p: int, kmax: int, n_iter: int, burnin: int, thin: int,
         seed: int, a_alpha: float, b_alpha: float):
    df = _load_clean_data(input_path)[config.VAR_COLUMNS].dropna().sort_index()
    y, x, dates, reg = build_var_design(df, config.VAR_COLUMNS, p)
    B_fixed = _read_baseline_B(df, baseline_path)
    out = run_dpm_shock(y, x, B_fixed, kmax, n_iter, burnin, thin, seed, a_alpha, b_alpha)
    out["dates_eff"] = np.array(dates, dtype="datetime64[ns]")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPM innovation mixture")
    parser.add_argument("--input", default=str(config.CLEAN_DIR / "var_monthly.parquet"))
    parser.add_argument("--baseline", default=str(config.POSTERIOR_DIR / "baseline_bvar.npz"))
    parser.add_argument("--p", type=int, default=config.P_LAGS)
    parser.add_argument("--kmax", type=int, default=config.DPMK_MAX)
    parser.add_argument("--n-iter", type=int, default=config.DPM_SHOCK_N_ITER)
    parser.add_argument("--burnin", type=int, default=config.DPM_SHOCK_BURNIN)
    parser.add_argument("--thin", type=int, default=config.DPM_SHOCK_THIN)
    parser.add_argument("--seed", type=int, default=config.DPM_SHOCK_SEED)
    parser.add_argument("--alpha-a", type=float, default=config.DPM_ALPHA_A)
    parser.add_argument("--alpha-b", type=float, default=config.DPM_ALPHA_B)
    args = parser.parse_args()
    main(args.input, args.baseline, args.p, args.kmax, args.n_iter, args.burnin, args.thin, args.seed, args.alpha_a, args.alpha_b)
