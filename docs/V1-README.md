# FreshFlow AI — stockout-aware demand and perishable ordering

FreshFlow AI is a Python-first ML engineering research prototype for estimating censored retail demand, forecasting next-day business-hour demand and making inventory recommendations under explicit cost and capacity constraints.

**Release 0.1.0 — empirical MVP.** It uses real FreshRetailNet-50K data, not a synthetic showcase or LLM wrapper. The dashboard is a historical decision lab; it is not connected to live inventory, purchasing or point-of-sale systems.

## Run the tested application locally

Python 3.12 is recommended. From this directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m uvicorn freshflow.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. Interactive API documentation is at **http://127.0.0.1:8000/docs**. The included compact derived benchmark artifacts and trained scikit-learn models make the dashboard usable without downloading the 115 MB source dataset. Only load joblib artifacts from a trusted source; the application never accepts model uploads.

Alternative: `docker compose up --build` with Docker Desktop installed. The Compose file binds to localhost. Container configuration is supplied but Docker execution was not verified in the development environment.

## Dashboard

![FreshFlow AI dashboard, real-data benchmark](docs/dashboard.png)

## What problem is being solved?

When perishable items become unavailable, recorded sales reveal only a lower bound on customer demand. Training on raw sales without accounting for stockouts can underpredict demand. Conversely, over-ordering increases spoilage.

FreshFlow estimates missing demand in censored hours using a historical store-product hourly profile, fits conditional quantile models, and recommends a target stock level under asymmetric shortage and excess-inventory costs. It shows the trade-off rather than optimizing one metric in isolation.

## Dataset and reproducibility

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) is provided by Dingdong Inc. under CC BY 4.0. The pinned revision and SHA-256 hashes are recorded in `artifacts/report.json`.

The default benchmark selects 1,200 store-product series deterministically from TRAIN keys, producing 116,400 daily records (including 8,400 official eval rows), 604 stores, 322 products and all 18 anonymized cities. Sales are normalized by the dataset provider. The target is the sum of observed quantities from 06:00 through 21:59; it is **not** physical units or actual currency.

Download, verify and reproduce:

```bash
python -m freshflow.train --download --series 1200 --seed 42
python -m pytest -q
python -m freshflow.infer --series 0:129
```

Raw parquet files are not included in the release. The downloader checks the published hashes before processing. The model trains on a deterministic cohort, not all 50,000 series. Increase `--series` only with adequate memory and runtime; comparative results must report the changed cohort and protocol.

### Fixed time partition

| Phase | Dates | Records |
|---|---|---:|
| Fit recovery profiles | 2024-03-28 through 2024-04-24 | 33,600 |
| Train forecasting models | 2024-04-25 through 2024-06-11 | 57,600 |
| Calibrate interval | 2024-06-12 through 2024-06-25 | 16,800 (9,502 clean) |
| Official held-out evaluation | 2024-06-26 through 2024-07-02 | 8,400 (4,911 clean) |

All target-day measured features are excluded. Lagged stockout status, price discount, weather, and past reconstructed/observed sales are used; only calendar features are known in advance. Each day-ahead test prediction may use yesterday's observations, but no model or interval is refit on the test set. The start-period imputation shown in the chart is retrospective profile fitting, not out-of-sample forecasting.

## Verified initial results

All metrics below are reproduced in `artifacts/report.json`. WAPE is absolute error divided by total observed demand (lower is better). Metrics are specific to the fixed cohort and period.

| Forecast | Held-out WAPE | Bias |
|---|---:|---:|
| Seasonal naive | 39.95% | -1.71% |
| Rolling mean (7 days) | **31.58%** | -1.96% |
| Raw-sales ML | 32.91% | -8.45% |
| Recovered-demand ML | 32.81% | +1.37% |

The stockout-aware model reduced systematic underprediction versus the matched raw-sales ML model, but **did not beat the rolling mean** in point WAPE. No state-of-the-art claim is made.

Artificially mask 3–8 consecutive business hours on the 4,911 fully available test days; compare with the original observable sales. Censored-sales-only WAPE is 37.72%; recovery WAPE is 22.64% (15.08 percentage points lower). This is **not validation of natural-stockout lost demand** because natural unobserved demand cannot be verified.

The conditional quantile interval targets 80% coverage; observed clean test coverage is 82.88%. The validation conformal adjustment was zero for this run. Serial dependence and distribution shift limit formal finite-sample coverage guarantees.

### Single-day replenishment replay

Assume each product has one-day shelf life, zero opening inventory, no carryover, no real ordering transaction and unlimited capacity by default. Use shortage cost weight = 3 and waste cost weight = 1. Evaluate the same clean days, where observed sales approximate realized demand.

| Policy | Scenario cost | Excess normalized qty | Unmet normalized qty | Fill rate |
|---|---:|---:|---:|---:|
| Seasonal naive | 4,904.62 | 1,149.19 | 1,251.81 | 79.17% |
| Rolling mean | 3,913.21 | 890.04 | 1,007.72 | 83.23% |
| Raw-sales ML | 4,463.42 | 734.98 | 1,242.81 | 79.32% |
| Recovered-demand ML | **3,860.66** | 1,026.98 | 944.56 | 84.28% |
| Quantile order policy | 3,958.96 | 3,038.68 | **306.76** | **94.90%** |

The quantile policy trades larger excess inventory for improved availability; it is not cheapest under the default weights. The recovered-demand median has the lowest simulated cost among these five policies under this scenario. Costs are unitless modeled weights, not measured savings. A different cost ratio or capacity may change the ranking.

## Architecture

```text
Pinned Parquet data -> validation + deterministic sampling
                  -> frozen recovery profiles + causal feature pipeline
                  -> raw-sales median and stockout-aware 10/50/90 quantile HGB models
                  -> calibration-only empirical conformal interval
                  -> official eval predictions + masked-recovery benchmark
                  -> one-day constrained newsvendor policy replay
                  -> versioned artifact outputs -> FastAPI -> responsive dashboard
```

The planner selects a target quantile corresponding approximately to shortage_cost / (shortage_cost + waste_cost), interpolating between q10, q50 and q90. Outside that range it clamps and warns. The order is max(0, min(target, capacity) - usable stock); it does not discard existing inventory. The next-day endpoint actually evaluates the persisted model on the final date's past-only feature vectors (2024-07-03); that date is outside evaluation and has no known outcome.

| Endpoint | Purpose |
|---|---|
| GET /api/health | Artifact readiness |
| GET /api/report | Full reproducible evaluation |
| GET /api/series | Paginated anonymized series search |
| GET /api/series/{key} | Historical estimates and evaluated forecasts |
| GET /api/next/{key} | Real saved-model inference on next unscored snapshot date |
| POST /api/plan | Constrained order recommendation |
| GET /api/replay | Cost and capacity scenario comparison |

## Repository structure

- `freshflow/data.py`: source checksum validation, deterministic sampling, Arrow data loading and schema checks.
- `freshflow/recovery.py`: fit/transform hourly profiles and artificial censoring test.
- `freshflow/forecast.py`: causal features, quantile training, quantile ordering, calibration, evaluation.
- `freshflow/inventory.py`: decision policy and historical simulator.
- `freshflow/train.py`: end-to-end training and results/artifact generation.
- `freshflow/infer.py`: load persisted models and generate next-day forecast.
- `freshflow/api.py`, `web/`: serving and interactive explorer.
- `tests/`: regression and API/ML policy checks.
- `artifacts/`: verified derived benchmark data, model and report.
- `scripts/smoke_browser.py`: full dashboard workflow smoke test (requires Playwright and a working Chromium installation).

## What comes next

The initial release deliberately avoids exaggerating results. Before presenting FreshFlow as a production system or strongest portfolio project, strengthen it with:

1. Train a shared temporal PyTorch model and compare it with the rolling mean/HGB using a **new, preregistered evaluation cohort or forward time period**. The current benchmark is already seen and should not be treated as a fresh tuning holdout.
2. Add capacity-constrained multi-product ordering, order lead times, shelf-life tracking and a multi-day simulator; run cost sensitivity and selection-bias analysis.
3. Add a data import contract and unit-aware retraining for a consenting real bakery/canteen, then shadow-test recommendations, actual availability and discarded stock. Do not apply models trained on normalized anonymized data directly to physical inventory.
4. Add signed model/version manifests, monitoring, retraining gates and actual deployment validation.

**Verification:** 32 Python tests passed, and the Chromium browser workflow passed on desktop and mobile. See [test results](docs/TEST-RESULTS.txt).

See [methodology and limitations](docs/METHODOLOGY.md) and [dataset attribution](docs/DATASET.md).
