# Agent Instructions: Bayesian Nonparametric VAR with HRS MPU (Monthly US)

This document is written for an automated coding agent (Claude Code / Codex / Cursor agent / etc.).
It specifies **exact variables, data sources, model specifications, outputs, and acceptance criteria**.

## Objective

Implement an end-to-end, reproducible pipeline to:

1. Download and clean monthly US macro data including **HRS Monetary Policy Uncertainty (MPU)** and **Excess Bond Premium (EBP)**.
2. Estimate three VAR-class models:
   - **Model 0:** Baseline Bayesian VAR (BVAR) with conjugate Matrix-Normal Inverse-Wishart (MNIW/NIW) prior.
   - **Model 1:** **Coefficient DPM** (Dirichlet Process Mixture) VAR: mixture-of-VAR regimes with regime-specific coefficients and covariances.
   - **Model 2:** **Shock DPM** VAR: DP mixture on innovations (MVP = 2-step residual mixture; optional full joint sampler).
3. Produce posterior summaries, diagnostics, and **IRFs to an MPU shock** (Cholesky identification).
4. Produce regime/state-dependent IRFs for Model 1.

Primary deliverable: a Python project that runs end-to-end and writes tables/figures.

---

## Repository Layout

Create the following structure:

```
mpu_bnp_var/
  AGENT.md
  README.md
  requirements.txt
  .env.example
  data_raw/
  data_clean/
  outputs/
    figures/
    tables/
    posterior_draws/
    logs/
  src/
    00_config.py
    01_download_data.py
    02_clean_merge.py
    03_baseline_bvar.py
    04_dpm_coeff_var.py
    05_dpm_shock_var.py
    06_irf_and_figures.py
    utils/
      io.py
      var_design.py
      priors.py
      sampling.py
      mcmc.py
      diagnostics.py
      irf.py
      plotting.py
```

All scripts must be runnable as:

```bash
python src/01_download_data.py
python src/02_clean_merge.py
...
```

Use deterministic seeds and save intermediate artifacts to disk.

---

## Dependencies

Use only standard, stable libraries. Suggested:

- `numpy`, `scipy`, `pandas`
- `matplotlib`
- `statsmodels` (optional, for sanity checks only)
- `openpyxl` (for XLSX)
- `requests`
- `fredapi` (recommended) **or** `pandas_datareader` (fallback)
- `pyarrow` (for parquet)

Write `requirements.txt` accordingly.

### FRED API key

If using `fredapi`, require an API key in environment variable `FRED_API_KEY`.
Provide `.env.example`:

```text
FRED_API_KEY=YOUR_KEY_HERE
```

Scripts must:
- Read the key from env.
- If missing: raise a clear error with instructions, OR fall back to cached files.

---

## Data Sources (hard-code URLs as constants)

### HRS MPU

Preferred source (authoritative): Fed IFDP supplemental XLSX.

```text
https://www.federalreserve.gov/econres/ifdp/files/ifdp1215_MPUIndex.xlsx
```

### Excess Bond Premium (EBP)

Fed Notes: monthly updated CSV.

```text
https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv
```

### FRED series

- Industrial Production Index: `INDPRO`
- CPI (All Urban Consumers): `CPIAUCSL`
- 1-year Treasury constant maturity: `GS1`

Optional robustness series:
- Moody’s Baa corporate yield: `BAA`
- Moody’s Aaa corporate yield: `AAA`

---

## Variable Set and Transformations

### Target baseline VAR vector (K=5)

Order matters (for Cholesky identification).

1. `ip`  = `100 * log(INDPRO)`
2. `cpi` = `100 * log(CPIAUCSL)`
3. `mpu` = `log(MPU_index)` (also store `mpu_level` for sensitivity)
4. `i1y` = `GS1` (percent)
5. `ebp` = `EBP` (percent)

**Final dataframe columns (baseline):**

```python
["ip", "cpi", "mpu", "i1y", "ebp"]
```

### Sample period

- Start: `1985-01-01`
- End: latest common month across series

### Frequency alignment

All series must be monthly. Convert dates to a monthly timestamp index.
Standard approach:
- Parse to pandas `Timestamp`.
- Convert to month-start or month-end consistently.
- Merge on monthly period.

### Missing data policy

- Merge all series.
- Keep common sample (complete-case) for baseline.
- Document effective sample length after applying lags.

Save cleaned dataset to:

- `data_clean/var_monthly.parquet`
- also export CSV for easy inspection.

---

## VAR Design Matrix

Let:

- `y_t` be K×1 vector.
- `x_t = [1, y_{t-1}', ..., y_{t-p}']'` be M×1 vector where `M = 1 + K*p`.

Build matrices after dropping first `p` rows:

- `Y` shape: `(T_eff, K)`
- `X` shape: `(T_eff, M)`

Implement in `utils/var_design.py`:

```python
def build_var_matrices(df: pd.DataFrame, p: int) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Return Y, X, dates_eff with intercept and p lags."""
```

---

## Model Specifications

### Common notation

- `K`: number of variables (baseline 5)
- `p`: lags (default 12)
- `M = 1 + K*p`

### Priors (default)

Use conjugate multivariate regression prior:

- `Sigma ~ InverseWishart(nu0, S0)`
- `B | Sigma ~ MatrixNormal(B0, V0, Sigma)`

Default hyperparameters (safe MVP):

- `B0 = 0_{M×K}`
- `V0 = (lambda^2) * I_M`, with `lambda = 10.0` (tune if needed)
- `nu0 = K + 2`
- `S0 = I_K` (or `diag(sample_var)`; document choice)

Implement in `utils/priors.py`.

---

## Model 0: Baseline BVAR (NIW Gibbs)

### Likelihood

```math
Y = X B + U,\quad u_t \sim N(0,\Sigma)
```

### Gibbs sampler

Iterate `N_iter` times with burn-in and thinning:

1. Sample `B | Sigma, Y, X` from Matrix-Normal posterior.
2. Sample `Sigma | B, Y, X` from Inverse-Wishart posterior.

Store:
- draws of `B`, `Sigma`
- log-likelihood per iteration

Implementation notes:
- Use Cholesky factors for stability.
- Verify shapes at every step.

---

## Model 1: Coefficient DPM VAR (Truncated Stick-Breaking)

### Likelihood

Introduce regime indicator `z_t ∈ {1..K_max}`.

```math
y_t = B_{z_t} x_t + u_t,\quad u_t\mid z_t=k \sim N(0,\Sigma_k)
```

### Truncated DP mixture

Use blocked Gibbs with truncation `K_max`.

Stick-breaking:

- `v_k ~ Beta(1, alpha)` for `k=1..K_max-1`, `v_{K_max}=1`
- `pi_k = v_k * Π_{j<k} (1-v_j)`

Concentration parameter:

- `alpha ~ Gamma(a_alpha, b_alpha)` with default `(2,1)`

### Regime-specific priors

For each regime k:

- `Sigma_k ~ IW(nu0, S0)`
- `B_k | Sigma_k ~ MN(B0, V0, Sigma_k)`

### Blocked Gibbs steps

Per iteration:

1. **Update allocations** `z_t`:
   
   ```math
   p(z_t=k) ∝ pi_k * N(y_t ; B_k x_t, Sigma_k)
   ```

2. **Update regime parameters** `(B_k, Sigma_k)` using conjugate posterior with data assigned to regime k:
   - Extract `X_k`, `Y_k` from rows where `z_t=k`.
   - Compute NIW posterior hyperparameters.
   - Sample `Sigma_k`, then `B_k`.

3. **Update stick-breaking weights** using counts `n_k = #{t: z_t=k}`:

   For `k=1..K_max-1`:

   ```math
   v_k ~ Beta(1 + n_k, alpha + Σ_{j>k} n_j)
   ```

   Set `v_{K_max}=1`, recompute `pi`.

4. **Update alpha**:
   - Implement Escobar–West auxiliary variable update (preferred), OR
   - Metropolis-Hastings on log(alpha) (acceptable).

### Output and interpretation assets

- Number of occupied regimes per iteration
- Posterior regime probabilities over time (heatmap)
- Regime-specific IRFs
- State-dependent IRFs (weighted by regime probabilities within sub-samples)

### Optional extension: sticky Markov regimes

MVP should be exchangeable mixture (steps above).
If time allows, add optional Markov switching with a sticky prior.
Put behind a flag `--markov`.

---

## Model 2: Shock DPM (Innovations Mixture)

### MVP implementation (2-step residual mixture) — REQUIRED

1. Fit Model 0 baseline BVAR (or OLS if necessary) to estimate `B_hat`.
2. Compute residuals:

```math
u_t = y_t - B_{hat} x_t
```

3. Fit a truncated DP mixture on `u_t`:

```math
u_t | s_t=k ~ N(0, Sigma_k)
```

- Same stick-breaking truncation as Model 1.
- `Sigma_k ~ IW(nu0, S0)`

Gibbs steps:
- Update `s_t` using likelihood under each `Sigma_k`.
- Update each `Sigma_k` using assigned residuals.
- Update `pi` via `v_k`.
- Update `alpha`.

### Optional full joint implementation

Optionally sample `B` jointly given mixture states and `Sigma_k`.
This is harder; implement only if stable.

---

## Identification and IRFs

### Cholesky ordering

Always use ordering:

```text
[ip, cpi, mpu, i1y, ebp]
```

Structural innovations are defined by Cholesky of `Sigma` (or `Sigma_k` in regime k).

### IRF horizon

- Default horizon: `H=48` months.
- Implement in `utils/irf.py` with companion-form recursion.

### Which shock?

- “MPU shock” = shock to 3rd variable (`mpu`) of size 1 standard deviation.

### Model-specific IRFs

- Model 0: IRF from each posterior draw.
- Model 1:
  - Regime-specific IRF for each k using `(B_k, Sigma_k)`.
  - State-dependent IRF:
    - Define a state split by EBP (e.g., high vs low: above/below median or top/bottom tercile).
    - Weight regime-specific IRFs by the average posterior regime probabilities in that state.
- Model 2:
  - Compare IRFs under low-variance vs high-variance residual regimes (optional).

### Output format

Save IRF arrays as `.npz`:

- `outputs/posterior_draws/irf_model0.npz`
- `outputs/posterior_draws/irf_model1_by_regime.npz`
- `outputs/posterior_draws/irf_model1_state_dependent.npz`
- `outputs/posterior_draws/irf_model2.npz`

Generate plots (PDF/PNG) with credible bands (median + 68/90%).

---

## Diagnostics and Quality Checks

Implement in `utils/diagnostics.py`:

- Trace plots:
  - Model 0: log-likelihood, selected B elements, selected Sigma elements
  - Model 1/2: alpha, occupied regimes count, log-likelihood
- Basic posterior predictive check:
  - simulate `y_t` one-step-ahead from posterior, compare distribution of residual norms

Sanity checks:
- Compare Model 0 posterior mean against OLS estimates.
- Ensure positive-definite covariance in every draw.
- Ensure mixture probabilities sum to 1.

---

## Runtime/Settings Defaults

Provide CLI args (or config constants) for:

- `N_iter` (default 20,000)
- `burn` (default 5,000)
- `thin` (default 10)
- `seed` (default 12345)
- `p` (default 12)
- `K_max` (default 10)

Also provide a **fast demo mode**:
- `N_iter=2,000`, `burn=500`, `thin=5`

---

## Outputs (Must Exist)

### Data
- `data_raw/` contains downloaded raw files
- `data_clean/var_monthly.parquet`
- `data_clean/var_monthly.csv`

### Tables
- Summary stats table
- Posterior mean/CI of key IRF quantities (e.g., peak response, cumulative response)

### Figures
- Time series plot: MPU and EBP
- Model 1 regime probability heatmap over time
- IRFs (baseline vs DPM variants)
- State-dependent IRFs (High EBP vs Low EBP)

### Posterior draws
- Save draws in `.npz` or `.parquet` under `outputs/posterior_draws/`

---

## Acceptance Criteria (Definition of Done)

1. Running scripts in order completes without manual intervention (except providing FRED key):

```bash
python src/01_download_data.py
python src/02_clean_merge.py
python src/03_baseline_bvar.py --fast
python src/04_dpm_coeff_var.py --fast
python src/05_dpm_shock_var.py --fast
python src/06_irf_and_figures.py
```

2. Cleaned dataset exists and has **exact columns**: `ip, cpi, mpu, i1y, ebp`.
3. Model scripts save posterior draws.
4. IRF script produces at least:
   - Baseline IRF plot to MPU shock
   - DPM-coeff regime/state IRF plot
   - DPM-shock comparison plot
5. Diagnostics plots exist.

---

## Implementation Notes / Pitfalls

- **Numerical stability:**
  - Use Cholesky, avoid explicit matrix inverse.
  - Add small jitter to covariance if needed.
- **Empty regimes:**
  - When `n_k = 0`, sample `(B_k, Sigma_k)` from the prior (do not crash).
- **Label switching:**
  - Regime labels in DPM are not identified. For plots, sort regimes by something stable (e.g., average EBP variance or regime weight `pi_k`).
- **Stationarity:**
  - Do not hard-enforce stationarity in MVP.
  - Optionally report the share of draws with explosive companion eigenvalues.
- **Speed:**
  - Vectorize allocation likelihood calculations.
  - Cache `X @ B_k` where possible.

---

## Optional Enhancements (If time remains)

1. Replace exchangeable DPM with time-dependent mixture weights (e.g., logistic stick-breaking depending on lagged MPU or EBP).
2. Add shadow rate alternative to `GS1` for ZLB robustness.
3. Add out-of-sample density forecast evaluation.

---

## README Expectations

README must include:
- Project summary
- Data sources
- How to set FRED key
- Run instructions
- Description of outputs

