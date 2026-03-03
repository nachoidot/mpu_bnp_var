from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap_config import load_config
from src.utils.var_design import build_var_design, coef_blocks_from_B
from src.utils.irf import irf_from_var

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


def _irf_draws(B_draws: np.ndarray, Sigma_draws: np.ndarray, p: int, shock_idx: int, H: int):
    ndraw = B_draws.shape[0]
    K = B_draws.shape[2]
    out = np.zeros((ndraw, H + 1, K))
    for d in range(ndraw):
        A = coef_blocks_from_B(B_draws[d], p, K)
        out[d] = irf_from_var(A, Sigma_draws[d], shock_idx=shock_idx, horizon=H)
    return out


def _irf_regime_weighted(B_draws: np.ndarray, Sigma_draws: np.ndarray, z_draws: np.ndarray, p: int,
                        shock_idx: int, H: int, ebp: np.ndarray | None = None,
                        state: str | None = None):
    """Return state-conditioned or unconditional weighted IRFs.

    state: None (unconditional), 'high', 'low'
    """
    ndraw, Kmax, M, K = B_draws.shape
    if ebp is None:
        idx = None
    else:
        med = np.nanmedian(ebp)
        idx = np.where(ebp >= med if state == 'high' else ebp < med)[0] if state in {'high', 'low'} else None

    out = np.zeros((ndraw, H + 1, K))
    for d in range(ndraw):
        reg_irf = np.zeros((Kmax, H + 1, K))
        for k in range(Kmax):
            A = coef_blocks_from_B(B_draws[d, k], p, K)
            reg_irf[k] = irf_from_var(A, Sigma_draws[d, k], shock_idx=shock_idx, horizon=H)

        z = z_draws[d]
        if idx is None:
            w = np.bincount(z, minlength=Kmax).astype(float)
        else:
            w = np.bincount(z[idx], minlength=Kmax).astype(float)
        if w.sum() == 0:
            w = np.ones(Kmax)
        w = w / w.sum()
        out[d] = np.tensordot(w, reg_irf, axes=(0, 0))

    return out


def _band(arr, qs=(0.05, 0.5, 0.95)):
    return np.quantile(arr, q=qs, axis=0)


def _plot_irf(ip_data: np.ndarray, lab: str, color: str, ax):
    # ip_data: (3, H+1, K)
    low = ip_data[:, :, 0][:, :, 0]
    med = ip_data[:, :, 0][:, :, 0]
    high = ip_data[:, :, 0][:, :, 0]
    low = low
    med = med
    high = high
    x = np.arange(ip_data.shape[1])
    ax.plot(x, med, label=lab, color=color)
    ax.fill_between(x, low, high, color=color, alpha=0.2)


def _plot_model_irf_q(ax, h, q_low, q_mid, q_high, label, color):
    ax.plot(h, q_mid, label=label, color=color)
    ax.fill_between(h, q_low, q_high, color=color, alpha=0.2)
    ax.axhline(0.0, color="black", lw=0.7)


def _plot_timeseries(df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(11, 4))
    ax1.plot(df.index, df["mpu"], color="#1f77b4", label="mpu (log)")
    ax1.set_ylabel("mpu")
    ax2 = ax1.twinx()
    ax2.plot(df.index, df["ebp"], color="#ff7f0e", alpha=0.7, label="ebp")
    ax2.set_ylabel("ebp")
    ax1.set_title("MPU and EBP")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "figure_mpu_ebp.png", dpi=220)
    plt.close(fig)


def _plot_regime_heatmap(z_draws: np.ndarray, Kmax: int):
    T = z_draws.shape[1]
    probs = np.zeros((T, Kmax))
    for t in range(T):
        probs[t] = np.bincount(z_draws[:, t], minlength=Kmax) / z_draws.shape[0]

    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(probs.T, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_xlabel("time")
    ax.set_ylabel("regime")
    fig.colorbar(im, ax=ax, label="Pr(z_t=k)")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "figure_regime_heatmap.png", dpi=220)
    plt.close(fig)


def main(clean_path: str, baseline_path: str, dpm_coeff_path: str, dpm_shock_path: str,
         p: int, H: int, shock_idx: int):
    df = _load_clean_data(clean_path).sort_index()
    y, x, dates, _ = build_var_design(df[config.VAR_COLUMNS], config.VAR_COLUMNS, p)
    ebp = df.loc[dates, "ebp"].to_numpy()

    _plot_timeseries(df)

    base = np.load(baseline_path, allow_pickle=True)
    B0 = base["B_draws"]
    S0 = base["Sigma_draws"]
    irf_base = _irf_draws(B0, S0, p, shock_idx, H)
    q_base = _band(irf_base)

    coeff = np.load(dpm_coeff_path, allow_pickle=True)
    Bc = coeff["B_draws"]
    Sc = coeff["Sigma_draws"]
    zc = coeff["z_draws"]
    irf_coeff = _irf_regime_weighted(Bc, Sc, zc, p, shock_idx, H, state=None)
    irf_coeff_high = _irf_regime_weighted(Bc, Sc, zc, p, shock_idx, H, ebp, state="high")
    irf_coeff_low = _irf_regime_weighted(Bc, Sc, zc, p, shock_idx, H, ebp, state="low")
    q_coeff = _band(irf_coeff)
    q_coeff_h = _band(irf_coeff_high)
    q_coeff_l = _band(irf_coeff_low)

    shock = np.load(dpm_shock_path, allow_pickle=True)
    Sz = shock["Sigma_draws"]
    zz = shock["z_draws"]

    # choose baseline B by cycle to match draws
    B_for_shock = np.zeros((Sz.shape[0], B0.shape[1], B0.shape[2]))
    for d in range(Sz.shape[0]):
        B_for_shock[d] = B0[d % B0.shape[0]]

    # shock model by cluster-weighted covariance and shared B in each draw
    irf_shock = np.zeros((Sz.shape[0], H + 1, len(config.VAR_COLUMNS)))
    for d in range(Sz.shape[0]):
        A = coef_blocks_from_B(B_for_shock[d], p, len(config.VAR_COLUMNS))
        reg = np.zeros((Sz.shape[1], H + 1, len(config.VAR_COLUMNS)))
        z = zz[d]
        w = np.bincount(z, minlength=Sz.shape[1]).astype(float)
        w = w / w.sum()
        for k in range(Sz.shape[1]):
            reg[k] = irf_from_var(A, Sz[d, k], shock_idx=shock_idx, horizon=H)
        irf_shock[d] = np.tensordot(w, reg, axes=(0, 0))
    q_shock = _band(irf_shock)

    h = np.arange(H + 1)
    fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    # baseline
    _plot_model_irf_q(ax[0], h, q_base[0, :, 0], q_base[1, :, 0], q_base[2, :, 0],
                     "Baseline BVAR", "tab:blue")
    ax[0].set_title("MPU shock IRF for IP (baseline)")

    _plot_model_irf_q(ax[1], h, q_coeff[0, :, 0], q_coeff[1, :, 0], q_coeff[2, :, 0],
                     "Coeff-DPM", "tab:orange")
    ax[1].set_title("MPU shock IRF for IP (Coeff-DPM)")

    _plot_model_irf_q(ax[2], h, q_shock[0, :, 0], q_shock[1, :, 0], q_shock[2, :, 0],
                     "Shock-DPM", "tab:green")
    ax[2].set_title("MPU shock IRF for IP (Shock-DPM)")

    for a in ax:
        a.set_ylabel("IRF")
        a.legend(loc="best")
    ax[2].set_xlabel("horizon")

    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "figure_irf_compare_ip.png", dpi=220)
    plt.close(fig)

    # statewise (high/low EBP) for coeff model, only IP response
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    _plot_model_irf_q(ax2, h, q_coeff_l[0, :, 0], q_coeff_l[1, :, 0], q_coeff_l[2, :, 0],
                     "Coeff-DPM, Low EBP", "tab:orange")
    _plot_model_irf_q(ax2, h, q_coeff_h[0, :, 0], q_coeff_h[1, :, 0], q_coeff_h[2, :, 0],
                     "Coeff-DPM, High EBP", "tab:red")
    ax2.set_title("State-wise IRF by EBP regime")
    ax2.set_xlabel("horizon")
    ax2.set_ylabel("IRF")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(config.FIGURE_DIR / "figure_statewise_coeff_ip.png", dpi=220)
    plt.close(fig2)

    _plot_regime_heatmap(zc, zc.shape[1])

    out = pd.DataFrame(
        {
            "baseline_p50_ip": q_base[1, :, 0],
            "coeff_p50_ip": q_coeff[1, :, 0],
            "shock_p50_ip": q_shock[1, :, 0],
            "coeff_high_p50_ip": q_coeff_h[1, :, 0],
            "coeff_low_p50_ip": q_coeff_l[1, :, 0],
            "baseline_lo": q_base[0, :, 0],
            "baseline_hi": q_base[2, :, 0],
            "coeff_lo": q_coeff[0, :, 0],
            "coeff_hi": q_coeff[2, :, 0],
            "shock_lo": q_shock[0, :, 0],
            "shock_hi": q_shock[2, :, 0],
        },
        index=h,
    )
    out.to_csv(config.TABLE_DIR / "irf_ip_summary.csv", index_label="horizon")

    print("saved IRF tables and figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IRF and figures")
    parser.add_argument("--clean", default=str(config.CLEAN_DIR / "var_monthly.parquet"))
    parser.add_argument("--baseline", default=str(config.POSTERIOR_DIR / "baseline_bvar.npz"))
    parser.add_argument("--dpm-coeff", default=str(config.POSTERIOR_DIR / "dpm_coeff_var.npz"))
    parser.add_argument("--dpm-shock", default=str(config.POSTERIOR_DIR / "dpm_shock_var.npz"))
    parser.add_argument("--p", type=int, default=config.P_LAGS)
    parser.add_argument("--h", type=int, default=config.HORIZON_IRF)
    parser.add_argument("--shock-idx", type=int, default=2)
    args = parser.parse_args()
    main(args.clean, args.baseline, args.dpm_coeff, args.dpm_shock, p=args.p, H=args.h, shock_idx=args.shock_idx)
