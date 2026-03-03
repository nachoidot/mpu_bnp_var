# MPU-BNP-VAR (Full Paper Pipeline)

이 저장소는 월별 미국 거시변수(`ip, cpi, mpu, i1y, ebp`)를 사용해
- Baseline Bayesian VAR (NIW prior, Gibbs)
- 계수 DPM(VAR coefficients mixture)
- 오차 DPM(innovations mixture)
을 추정하고, IRF 및 상태별 해석 그래프를 생성하는 **Full paper ready** 파이프라인입니다.

## 사용법

```bash
python src/01_download_data.py
python src/02_clean_merge.py --mpu-source data_raw/HRS_MPU_monthly.xlsx
python src/03_baseline_bvar.py
python src/04_dpm_coeff_var.py --baseline outputs/posterior_draws/baseline_bvar.npz
python src/05_dpm_shock_var.py --baseline outputs/posterior_draws/baseline_bvar.npz
python src/06_irf_and_figures.py
```

각 단계는 `outputs/` 하위에 결과를 저장합니다.

- 정리된 데이터: `data_clean/var_monthly.parquet`
- 사후추출치: `outputs/posterior_draws/`
- 그림/표: `outputs/figures/`, `outputs/tables/`

## 환경 변수

`FRED_API_KEY`는 `.env`에서 자동 로드됩니다.

```bash
FRED_API_KEY=your_fred_api_key
```

### 폴더 구조

```text
mpu_bnp_var/
  README.md
  requirements.txt
  pipeline_full.md
  src/
    00_config.py
    01_download_data.py
    02_clean_merge.py
    03_baseline_bvar.py
    04_dpm_coeff_var.py
    05_dpm_shock_var.py
    06_irf_and_figures.py
    utils/
      var_design.py
      priors.py
      sampling.py
      irf.py
      dpm_utils.py
  data_raw/
  data_clean/
  outputs/
    tables/
    figures/
    posterior_draws/
  notebooks/
    00_pipeline_audit.ipynb
```

## 핵심 설정

- 기본 lag: 12
- 표본 시작: 1985-01-01
- IRF horizon: 48
- Cholesky ordering: `[ip, cpi, mpu, i1y, ebp]`
- MPU 충격: 3번째 변수(mpu)
