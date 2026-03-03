from __future__ import annotations

import argparse
import re
from pathlib import Path
import shutil
import sys

import pandas as pd
import requests
from fredapi import Fred
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bootstrap_config import load_config

config = load_config()


def _download_binary(url: str, out_path: Path, timeout: int = 60) -> None:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(r.content)


def _is_url(path_or_url: str) -> bool:
    p = urlparse(str(path_or_url))
    return p.scheme in {"http", "https"}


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


def _resolve_mpu_source(requested: str | None) -> tuple[bool, Path]:
    if requested:
        if _is_url(requested):
            return True, Path(requested)
        p = Path(requested)
        if p.exists():
            return False, p
        raise FileNotFoundError(f"MPU source not found: {requested}")

    preferred = config.RAW_DIR / config.MPU_XLSX_PREFERRED
    fallback = config.RAW_DIR / config.MPU_XLSX_FALLBACK
    if preferred.exists():
        return False, preferred
    if fallback.exists():
        return False, fallback
    return True, Path(config.URL_HRS_MPU_XLSX)


def _extract_mpu_span_from_xlsx(path: Path) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    if not path.exists():
        return None, None

    xls = pd.ExcelFile(path)
    best: tuple[pd.DataFrame, int] | None = None
    best_valid = 0

    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        if df.empty or df.shape[1] < 2:
            continue

        cols = [str(c).lower() for c in df.columns]
        d_candidates = [df.columns[i] for i, c in enumerate(cols) if any(k in c for k in ["date", "month", "time", "period"])]
        m_candidates = [df.columns[i] for i, c in enumerate(cols) if "mpu" in c or "uncert" in c]
        if not d_candidates or not m_candidates:
            continue

        dcol = d_candidates[0]
        mcol = m_candidates[0]
        tmp = df[[dcol, mcol]].copy().rename(columns={dcol: "date", mcol: "mpu_raw"})
        tmp["date"] = tmp["date"].map(_parse_month_start)
        tmp["mpu_raw"] = pd.to_numeric(tmp["mpu_raw"], errors="coerce")
        tmp = tmp.dropna(subset=["date", "mpu_raw"])[["date", "mpu_raw"]]
        if len(tmp) > best_valid:
            best = (tmp, len(tmp))
            best_valid = len(tmp)

    if best is None:
        # Try explicit year+month structure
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
            ycol = y_candidates[0]
            mcol = m_candidates[0]
            xcol = x_candidates[0]
            tmp = df[[ycol, mcol, xcol]].copy().rename(
                columns={ycol: "year", mcol: "month", xcol: "mpu_raw"}
            )
            tmp["year"] = pd.to_numeric(tmp["year"], errors="coerce")
            tmp["month"] = pd.to_numeric(tmp["month"], errors="coerce")
            tmp["date"] = pd.to_datetime(
                tmp["year"].astype("Int64").astype(str).str.zfill(4).str.cat(tmp["month"].astype("Int64").astype(str).str.zfill(2), sep="-")
                + "-01",
                errors="coerce",
            )
            tmp["mpu_raw"] = pd.to_numeric(tmp["mpu_raw"], errors="coerce")
            tmp = tmp.dropna(subset=["date", "mpu_raw"])[["date", "mpu_raw"]]
            if len(tmp) > best_valid:
                best = (tmp, len(tmp))
                best_valid = len(tmp)

    if best is None:
        return None, None

    tmp = best[0].set_index("date").sort_index()
    tmp = tmp[~tmp.index.duplicated(keep="first")]
    if tmp.empty:
        return None, None
    return tmp.index.min(), tmp.index.max()


def _resolve_download_window(
    requested_start: str | None,
    requested_end: str | None,
    mpu_span: tuple[pd.Timestamp | None, pd.Timestamp | None],
) -> tuple[str, str | None]:
    start = pd.to_datetime(requested_start) if requested_start else pd.Timestamp(config.START_DATE)
    end = pd.to_datetime(requested_end) if requested_end else None

    mpu_start, mpu_end = mpu_span
    if requested_start is None and mpu_start is not None:
        start = max(start, max(pd.Timestamp(config.START_DATE), mpu_start))
    if requested_end is None and mpu_end is not None:
        end = mpu_end

    if pd.isna(end):
        end = None
    start_out = start.strftime("%Y-%m-%d") if pd.notna(start) else config.START_DATE
    end_out = end.strftime("%Y-%m-%d") if pd.notna(end) else None
    return start_out, end_out


def _download_fred_series(api_key: str, series_id: str, sid: str, out_path: Path, start: str, end: str | None) -> None:
    fred = Fred(api_key=api_key)
    s = fred.get_series(series_id, observation_start=start, observation_end=end)
    df = pd.DataFrame({"date": pd.to_datetime(s.index), sid.lower(): pd.to_numeric(s.values, errors="coerce")})
    df.to_csv(out_path, index=False)


def main(start: str | None, end: str | None, mpu_source: str | None):
    key = config.get_fred_api_key()
    mpu_is_url, resolved_mpu = _resolve_mpu_source(mpu_source)

    if mpu_is_url:
        out_mpu = config.RAW_DIR / config.MPU_XLSX_FALLBACK
        print(f"download HRS MPU source url -> {out_mpu}")
        _download_binary(str(resolved_mpu), out_mpu)
    else:
        out_mpu = config.RAW_DIR / config.MPU_XLSX_FALLBACK
        if resolved_mpu != out_mpu:
            print(f"use local MPU source -> {resolved_mpu}")
            shutil.copy2(resolved_mpu, out_mpu)
        else:
            print(f"use local MPU source -> {out_mpu}")

    mpu_span = _extract_mpu_span_from_xlsx(out_mpu)
    download_start, download_end = _resolve_download_window(start, end, mpu_span)
    print(f"download window by MPU alignment: {download_start} ~ {download_end or 'latest'}")

    for alias, sid in config.FRED_SERIES.items():
        out = config.RAW_DIR / f"fred_{alias}_{sid}.csv"
        print(f"download FRED: {sid} -> {out}")
        _download_fred_series(key, sid, sid, out, start=download_start, end=download_end)

    out_ebp = config.RAW_DIR / "ebp_raw.csv"
    print(f"download EBP -> {out_ebp}")
    _download_binary(config.URL_EBP_CSV, out_ebp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None, help="FRED/EBP macro start date. If omitted, aligned to MPU start (>= 1985-01).")
    parser.add_argument("--end", default=config.END_DATE)
    parser.add_argument(
        "--mpu-source",
        default=None,
        help="MPU source file path or URL. Defaults to data_raw/HRS_MPU_monthly.xlsx if exists, else data_raw/hrs_mpu_raw.xlsx, else IFDP URL.",
    )
    args = parser.parse_args()
    main(args.start, args.end, args.mpu_source)
