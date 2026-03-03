from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap_config import load_config

config = load_config()


def _parse_month_start(value) -> pd.Timestamp | pd.NaT:
    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        return value.to_period("M").to_timestamp("MS")

    if isinstance(value, str):
        s = value.strip().lower().replace(" ", "")
        if not s:
            return pd.NaT

        m = re.fullmatch(r"(\d{4})m(\d{1,2})", s)
        if m:
            year, mon = int(m.group(1)), int(m.group(2))
            if 1 <= mon <= 12:
                return pd.Timestamp(f"{year:04d}-{mon:02d}-01")

        dt = pd.to_datetime(s, errors="coerce")
        if pd.notna(dt):
            return pd.Timestamp(dt).to_period("M").to_timestamp("MS")
        return pd.NaT

    dt = pd.to_datetime(value, errors="coerce")
    if pd.notna(dt):
        return pd.Timestamp(dt).to_period("M").to_timestamp("MS")
    return pd.NaT


def _read_fred_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"unexpected FRED file format: {path}")
    dcol = df.columns[0]
    vcol = df.columns[1]
    out = df[[dcol, vcol]].copy()
    out[dcol] = pd.to_datetime(out[dcol], errors="coerce")
    out[vcol] = pd.to_numeric(out[vcol], errors="coerce")
    out = out.rename(columns={dcol: "date", vcol: vcol.lower()}).dropna()
    out = out.set_index("date").sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out.resample("MS").first()


def _read_ebp_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    dcol_candidates = [c for c in raw.columns if any(k in str(c).lower() for k in ["date", "month", "time", "period"])]
    vcol_candidates = [c for c in raw.columns if "ebp" in str(c).lower() or "value" in str(c).lower()]
    dcol = dcol_candidates[0] if dcol_candidates else raw.columns[0]
    vcol = vcol_candidates[0] if vcol_candidates else raw.columns[1] if raw.shape[1] > 1 else raw.columns[0]
    out = raw[[dcol, vcol]].copy().rename(columns={dcol: "date", vcol: "ebp_raw"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["ebp_raw"] = pd.to_numeric(out["ebp_raw"], errors="coerce")
    out = out.dropna().set_index("date").sort_index()
    out = out[~out.index.duplicated(keep="first")]
    return out.resample("MS").first()


def _read_mpu_xlsx(path: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(path)
    best: tuple[pd.DataFrame, int] | None = None
    best_valid = -1

    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        if df.empty or df.shape[1] < 2:
            continue

        cols = [str(c).lower() for c in df.columns]
        date_candidates = [df.columns[i] for i, c in enumerate(cols) if any(k in c for k in ["date", "month", "time", "period"])]
        mpu_candidates = [df.columns[i] for i, c in enumerate(cols) if "mpu" in c or "uncert" in c]
        if not date_candidates or not mpu_candidates:
            continue

        dcol = date_candidates[0]
        mcol = mpu_candidates[0]
        tmp = df[[dcol, mcol]].copy().rename(columns={dcol: "date", mcol: "mpu_raw"})
        tmp["date"] = tmp["date"].map(_parse_month_start)
        tmp["mpu_raw"] = pd.to_numeric(tmp["mpu_raw"], errors="coerce")
        tmp = tmp.dropna(subset=["date", "mpu_raw"])[["date", "mpu_raw"]]
        if len(tmp) > best_valid:
            best = (tmp, len(tmp))
            best_valid = len(tmp)

    if best is None:
        # Fall back to explicit year/month sheet format
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            if df.empty:
                continue
            cols = [str(c).lower() for c in df.columns]
            y_candidates = [df.columns[i] for i, c in enumerate(cols) if c == "year"]
            m_candidates = [df.columns[i] for i, c in enumerate(cols) if c == "month"]
            x_candidates = [df.columns[i] for i, c in enumerate(cols) if "mpu" in c or "uncert" in c]
            if not (y_candidates and m_candidates and x_candidates):
                continue
            ycol, mcol, xcol = y_candidates[0], m_candidates[0], x_candidates[0]
            tmp = df[[ycol, mcol, xcol]].copy().rename(
                columns={ycol: "year", mcol: "month", xcol: "mpu_raw"}
            )
            tmp["year"] = pd.to_numeric(tmp["year"], errors="coerce")
            tmp["month"] = pd.to_numeric(tmp["month"], errors="coerce")
            tmp["date"] = pd.to_datetime(
                tmp["year"].astype("Int64").astype(str).str.zfill(4)
                + "-"
                + tmp["month"].astype("Int64").astype(str).str.zfill(2)
                + "-01",
                errors="coerce",
            )
            tmp["mpu_raw"] = pd.to_numeric(tmp["mpu_raw"], errors="coerce")
            tmp = tmp.dropna(subset=["date", "mpu_raw"])[["date", "mpu_raw"]]
            if len(tmp) > best_valid:
                best = (tmp, len(tmp))
                best_valid = len(tmp)

    if best is None:
        raise ValueError(f"cannot parse MPU XLSX: {path}")

    tmp = best[0].set_index("date").sort_index()
    tmp = tmp[~tmp.index.duplicated(keep="first")]
    return tmp.resample("MS").first()


def _resolve_mpu_source(requested: str | None) -> Path:
    if requested:
        p = Path(requested)
        if p.exists():
            return p
        raise FileNotFoundError(f"MPU source not found: {requested}")

    preferred = config.RAW_DIR / config.MPU_XLSX_PREFERRED
    fallback = config.RAW_DIR / config.MPU_XLSX_FALLBACK
    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    raise FileNotFoundError(
        "MPU source file not found. Run `python src/01_download_data.py --mpu-source <path>` "
        "or provide --mpu-source with a local xlsx file."
    )


def main(start: str | None, end: str | None, mpu_source: str | None, keep_mpu_level: bool = False):
    # read fred
    frames = []
    for alias, sid in config.FRED_SERIES.items():
        f = config.RAW_DIR / f"fred_{alias}_{sid}.csv"
        tmp = _read_fred_csv(f)
        if sid == "INDPRO":
            tmp = tmp.rename(columns={sid.lower(): "indpro"})
        elif sid == "CPIAUCSL":
            tmp = tmp.rename(columns={sid.lower(): "cpi"})
        elif sid == "GS1":
            tmp = tmp.rename(columns={sid.lower(): "i1y"})
        frames.append(tmp)

    ebp = _read_ebp_csv(config.RAW_DIR / "ebp_raw.csv").rename(columns={"ebp_raw": "ebp"})
    mpu_path = _resolve_mpu_source(mpu_source)
    mpu = _read_mpu_xlsx(mpu_path)
    frames.extend([ebp, mpu])

    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, left_index=True, right_index=True, how="inner")

    mpu_start = mpu.index.min()
    mpu_end = mpu.index.max()
    start_dt = pd.to_datetime(start) if start else None
    end_dt = pd.to_datetime(end) if end else None

    if start_dt is None:
        start_dt = max(pd.Timestamp(config.START_DATE), mpu_start)
    if end_dt is None:
        end_dt = mpu_end

    if start_dt is not None:
        df = df[df.index >= start_dt]
    if end_dt is not None:
        df = df[df.index <= end_dt]
    df = df.sort_index()
    df = df.dropna()

    out = pd.DataFrame(index=df.index)
    out["ip"] = 100.0 * np.log(df["indpro"].astype(float))
    out["cpi"] = 100.0 * np.log(df["cpi"].astype(float))
    out["mpu"] = np.log(df["mpu_raw"].astype(float))
    out["i1y"] = df["i1y"].astype(float)
    out["ebp"] = df["ebp"].astype(float)
    if keep_mpu_level:
        out["mpu_level"] = df["mpu_raw"].astype(float)

    out = out.dropna().sort_index()
    # parquet is preferred for downstream scripts; fallback to csv if dependency missing
    parquet_path = config.CLEAN_DIR / "var_monthly.parquet"
    csv_path = config.CLEAN_DIR / "var_monthly.csv"
    try:
        out.to_parquet(parquet_path)
    except Exception as exc:
        print(f"parquet save failed ({type(exc).__name__}: {exc}), save csv fallback")
    out.to_csv(config.CLEAN_DIR / "var_monthly.csv")

    if parquet_path.exists():
        print(f"saved -> {parquet_path}")
    else:
        print(f"saved -> {csv_path} (fallback)")
    print(f"rows: {len(out)}, span: {out.index.min().date()} ~ {out.index.max().date()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument(
        "--mpu-source",
        default=None,
        help=(
            "MPU source xlsx path. Defaults to data_raw/HRS_MPU_monthly.xlsx if exists, "
            f"otherwise {config.MPU_XLSX_FALLBACK}."
        ),
    )
    parser.add_argument("--keep-mpu-level", action="store_true")
    args = parser.parse_args()
    main(args.start, args.end, args.mpu_source, keep_mpu_level=args.keep_mpu_level)
