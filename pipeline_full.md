# Full-paper Pipeline (MPU + BNP-VAR)

## 1. 데이터/변수 정의

- `ip = 100 * log(INDPRO)`
- `cpi = 100 * log(CPIAUCSL)`
- `mpu = log(MPU_index)` (optionally also keep level)
- `i1y = GS1`
- `ebp = EBP_value`

목표 표본: 1985-01 ~ 데이터 가용 최댓값(월별)

## 2. 데이터 소스

- HRS MPU: https://www.federalreserve.gov/econres/ifdp/files/ifdp1215_MPUIndex.xlsx
- EBP: https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv
- FRED: INDPRO, CPIAUCSL, GS1

## 3. 모델

### Model 0: Baseline BVAR (NIW)

- `y_t = Bx_t + u_t`, `u_t ~ N(0, Sigma)`
- NIW prior with matrix-normal on `B` and inverse-Wishart on `Sigma`

### Model 1: Coefficient-DPM

- `z_t in 1..K_max`
- 각 레짐별 `(B_k, Sigma_k)`
- stick-breaking 가중치 업데이트, Escobar-West `alpha`

### Model 2: Shock-DPM

- `y_t = Bx_t + u_t`, `u_t | s_t=k ~ N(0, Sigma_k)`
- Full-joint는 옵션으로 추후 확장 가능, MVP는 residual DP mixture 기본 구현

## 4. IRF/식별

- `Cholesky` 식별 순서 `[ip,cpi,mpu,i1y,ebp]`
- MPU shock는 3번째 변수
- horizon: 48
- 모델1/2 모두 posterior draw 기반 band 포함

## 5. 산출물

- `data_clean/var_monthly.parquet`
- posterior draws: `outputs/posterior_draws/`
- 그림: `outputs/figures/`
- 표: `outputs/tables/`
- 감사 노트북: `notebooks/00_pipeline_audit.ipynb`
