from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap_config import load_config
from src.utils.var_design import build_var_design
from src.utils.priors import default_niw_prior, niw_posterior
from src.utils.sampling import sample_matrix_normal, invwishart_draw, mvn_logpdf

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


def run_baseline_bvar(df: pd.DataFrame, p: int, n_iter: int, burnin: int, thin: int, lam: float, seed: int):
    y, x, dates, reg_names = build_var_design(df, config.VAR_COLUMNS, p)
    rng = np.random.default_rng(seed)
    T, K = y.shape
    M = x.shape[1]

    prior = default_niw_prior(K=K, M=M, lam=lam)
    invV0 = np.linalg.inv(prior.V0)

    YtY = y.T @ y
    B = prior.B0.copy()
    Sigma = np.cov(y, rowvar=False)

    B_draws = []
    Sigma_draws = []
    for it in range(n_iter):
        Bn, Vn, nu_n, Sn = niw_posterior(y, x, prior)
        Sigma = invwishart_draw(df=nu_n, scale=Sn, rng=rng)
        B = sample_matrix_normal(Bn, Vn, Sigma, rng)

        if it >= burnin and ((it - burnin) % thin == 0):
            B_draws.append(B.copy())
            Sigma_draws.append(Sigma.copy())

    B_draws = np.asarray(B_draws)
    Sigma_draws = np.asarray(Sigma_draws)

    # log-likelihood for saved draws
    ll = []
    for bi, si in zip(B_draws, Sigma_draws):
        v = 0.0
        invS = np.linalg.inv(si)
        for t in range(T):
            resid = y[t] - x[t] @ bi
            v += mvn_logpdf(resid, si)
        ll.append(v)

    np.savez_compressed(
        config.POSTERIOR_DIR / "baseline_bvar.npz",
        B_draws=B_draws,
        Sigma_draws=Sigma_draws,
        dates_eff=np.array(dates, dtype="datetime64[ns]"),
        regressor_names=np.array(reg_names, dtype=object),
        ll=np.array(ll),
    )

    # quick tables
    pd.DataFrame(B_draws.mean(axis=0), index=reg_names, columns=config.VAR_COLUMNS).to_csv(
        config.TABLE_DIR / "baseline_B_mean.csv"
    )
    pd.DataFrame(Sigma_draws.mean(axis=0), index=config.VAR_COLUMNS, columns=config.VAR_COLUMNS).to_csv(
        config.TABLE_DIR / "baseline_Sigma_mean.csv"
    )

    print(f"saved baseline posterior -> {config.POSTERIOR_DIR / 'baseline_bvar.npz'}")
    return B_draws, Sigma_draws, dates


def main(input_path: str, p: int, n_iter: int, burnin: int, thin: int, lam: float, seed: int):
    df = _load_clean_data(input_path)
    df = df[config.VAR_COLUMNS].dropna()
    run_baseline_bvar(df, p=p, n_iter=n_iter, burnin=burnin, thin=thin, lam=lam, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline BVAR")
    parser.add_argument("--input", default=str(config.CLEAN_DIR / "var_monthly.parquet"))
    parser.add_argument("--p", type=int, default=config.P_LAGS)
    parser.add_argument("--n-iter", type=int, default=config.BVAR_N_ITER)
    parser.add_argument("--burnin", type=int, default=config.BVAR_BURNIN)
    parser.add_argument("--thin", type=int, default=config.BVAR_THIN)
    parser.add_argument("--lam", type=float, default=config.BVAR_LAMBDA)
    parser.add_argument("--seed", type=int, default=config.BVAR_SEED)
    args = parser.parse_args()
    main(args.input, p=args.p, n_iter=args.n_iter, burnin=args.burnin, thin=args.thin, lam=args.lam, seed=args.seed)
