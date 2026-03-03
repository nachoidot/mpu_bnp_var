from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

# project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# load .env from this project and parent directory
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(PROJECT_ROOT.parent / ".env", override=False)

# ------------------------------
# data
# ------------------------------
START_DATE = "1985-01-01"
END_DATE = None

URL_EBP_CSV = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
URL_HRS_MPU_XLSX = "https://www.federalreserve.gov/econres/ifdp/files/ifdp1215_MPUIndex.xlsx"
MPU_XLSX_PREFERRED = "HRS_MPU_monthly.xlsx"
MPU_XLSX_FALLBACK = "hrs_mpu_raw.xlsx"

FRED_SERIES = {
    "indpro": "INDPRO",
    "cpi": "CPIAUCSL",
    "i1y": "GS1",
}

VAR_COLUMNS = ["ip", "cpi", "mpu", "i1y", "ebp"]

# ------------------------------
# I/O paths
# ------------------------------
RAW_DIR = PROJECT_ROOT / "data_raw"
CLEAN_DIR = PROJECT_ROOT / "data_clean"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
POSTERIOR_DIR = OUTPUT_DIR / "posterior_draws"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
for p in (RAW_DIR, CLEAN_DIR, OUTPUT_DIR, TABLE_DIR, FIGURE_DIR, POSTERIOR_DIR, NOTEBOOK_DIR):
    p.mkdir(parents=True, exist_ok=True)

# ------------------------------
# VAR + sampler
# ------------------------------
P_LAGS = 12
HORIZON_IRF = 48

BVAR_N_ITER = 4000
BVAR_BURNIN = 1000
BVAR_THIN = 4
BVAR_LAMBDA = 10.0
BVAR_SEED = 202601

DPMK_MAX = 10
DPM_ALPHA_A = 2.0
DPM_ALPHA_B = 1.0
DPM_COEFF_N_ITER = 5000
DPM_COEFF_BURNIN = 1000
DPM_COEFF_THIN = 5
DPM_COEFF_SEED = 202602

DPM_SHOCK_N_ITER = 4500
DPM_SHOCK_BURNIN = 1000
DPM_SHOCK_THIN = 5
DPM_SHOCK_SEED = 202603


@dataclass(frozen=True)
class DataSpec:
    start_date: str = START_DATE
    end_date: str | None = END_DATE
    lag: int = P_LAGS


def get_fred_api_key() -> str:
    key = os.getenv("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is missing. Set env var in .env then retry.")
    return key
