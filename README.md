# FreshFlow AI — stockout-aware forecasting and perishable inventory intelligence

FreshFlow is an applied AI/ML research prototype that estimates censored retail demand, learns seven-day probabilistic forecasts, and supports constraint-aware replenishment. It uses real FreshRetailNet-50K data; the models and measured evaluation are included rather than mocked.

**Release 0.2.0** includes a trained PyTorch temporal CNN, independent series holdout, calibrated uncertainty, scenario-based shared-capacity optimization, FEFO inventory replay, local retailer shadow evaluation, verified model artifacts, an interactive FastAPI dashboard, tests and a reproducible training pipeline.

**[Open the live FastAPI application](https://freshflow-ai-live.onrender.com/)** · **[Instant browser fallback](https://prannoychandola.github.io/FreshFlow-AI/demo/)** · [API docs](https://freshflow-ai-live.onrender.com/docs) · [Hosting and verification](docs/HOSTING.md)

> **Scope:** research and decision support, not a live point-of-sale integration or production ordering system. Quantities in the public benchmark are normalized; commercial savings and field validation have not been established.

![FreshFlow V2 dashboard](docs/dashboard-v2.png)

## Run locally

Use Python 3.12. In the repository directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-v2.txt
python -m uvicorn freshflow.api:app --host 127.0.0.1 --port 8000
```

- **V2 studio:** http://127.0.0.1:8000
- **V1 baseline laboratory:** http://127.0.0.1:8000/v1
- **OpenAPI docs:** http://127.0.0.1:8000/docs

The saved inference weights and derived data are supplied, so the application does not require the 115 MB upstream dataset, keys, paid API or GPU to start. PyTorch CPU dependencies are required. The Docker/Compose serving image runs the complete V1 and V2 FastAPI application on a memory-limited CPU host using NumPy inference of the exported trained PyTorch weights. Run `docker compose up --build`; the service binds to localhost. The full PyTorch training pipeline remains available with the local Python setup above. The original and lightweight runtimes use the same frozen model; CI compares them over all 1,200 next-snapshot input series.

## Public deployment and browser fallback

The [live Render service](https://freshflow-ai-live.onrender.com/) runs the full V1 and V2 FastAPI application, including all 1,200 V2 evaluation series, actual next-snapshot inference, and joint constrained planning. It uses the precisely tested NumPy/SciPy serving runtime with the same trained PyTorch weights. Free compute can sleep; the independent fallback below requires no server.

The standalone GitHub Pages interface runs the exported trained Temporal CNN directly in JavaScript and solves the same age-aware scenario LP in a Web Worker. It has 24 high-volume selectable evaluation series, chosen using pre-evaluation history; its displayed aggregate metrics are for all 1,200 held-out series. It defaults to the **July 3, 2024 unscored snapshot** for actual model inference; earlier dates display frozen historical forecasts. There is no remote API, live POS connection, or live operational data. The complete Python FastAPI application supports all 1,200 series both locally and on Render.

Run the portable demo locally with `python -m http.server 8765 --directory docs`, then open http://127.0.0.1:8765/demo/. Compare it with the Python implementation using `node browser/test-parity.mjs`.

## Why stockout-aware demand matters

When a bakery sells out at 2 PM, its sales record stops reflecting customer demand. This is censoring. Learning a forecast from those low or zero sales alone can perpetuate shortages. FreshFlow treats availability explicitly, estimates a lower-bound-compatible demand proxy, compares forecasts against strong baselines and translates uncertain forecasts into scenario decisions.

The [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) contains hourly stockout status and anonymized retail sales. This project pins the source revision and verifies both downloaded files via SHA-256. See [data attribution](docs/DATASET.md) and [V2 protocol](docs/V2-PROTOCOL.md).

## Empirical results — V2

**465,600 daily records** drawn from 4,800 store-product series: 3,600 development series, 1,200 evaluation series disjoint from development and the previously evaluated V1 cohort. The source has 50,000 series; V2 does not claim to train on all of them. There are 8,400 new daily evaluation origins, including 5,007 fully available day-ahead targets. Target = 06:00–21:59 observed business-hour sales on fully stocked days; normalized quantities.

| Day-ahead forecast | WAPE ↓ | Bias |
|---|---:|---:|
| Seasonal naive (one week lag) | 42.08% | +0.63% |
| Seven-day rolling mean | 33.22% | -1.01% |
| Raw-sales HGB | 31.66% | -5.88% |
| Recovered-demand HGB | 32.16% | +4.91% |
| **Temporal CNN (validation-selected)** | **30.28%** | -6.06% |

The selected PyTorch model improves WAPE over the rolling mean by 2.95 percentage points (8.87% relative). The paired series-cluster bootstrap interval for the WAPE change is **[-3.86, -1.87] percentage points**, descriptive because stores/products and time may be correlated. Validation selected neural weight 1.0, so the selected blend and CNN are identical for this release; the report shows both to preserve the protocol. These are same-cohort V2 comparisons; do not compare V1 and V2 percentages as a controlled improvement because their evaluation cohorts differ.

**Stockout recovery:** masking 3–8 contiguous hours on 5,007 observable new-series days gave WAPE 37.65% using censored sales alone versus 22.43% after recovery. This cannot measure true natural-stockout demand, which is unobserved.

**Uncertainty:** nominal day-ahead interval coverage 80%, empirical 80.23%; the seven horizons are evaluated separately in the dashboard/report. Calibrated coverage is empirical under dependent time-series observations, not a formal guarantee.

| Horizon | Clean targets | Rolling WAPE | Selected WAPE | Coverage |
|---:|---:|---:|---:|---:|
| 1 | 5,007 | 33.22% | 30.28% | 80.23% |
| 2 | 4,280 | 33.84% | 31.12% | 80.16% |
| 3 | 3,539 | 33.77% | 31.22% | 80.96% |
| 4 | 2,720 | 34.30% | 31.18% | 81.40% |
| 5 | 1,909 | 35.65% | 32.15% | 80.15% |
| 6 | 1,300 | 35.33% | 32.07% | 80.23% |
| 7 | 638 | 35.75% | 33.51% | 81.50% |

## Multi-day inventory replay

The planner is a scenario-based linear optimization over a common order schedule, scenario-specific sales/stock flows, perishable age buckets, lead time, shared capacity, daily order limit, and weighted shortage/expiry/holding/ordering costs. It supports up to eight store-product series sharing **hypothetical** storage. The low/median/high probability weights 20/60/20% and comoving paths are a simplifying assumption, not a learned joint distribution. LP recourse is allowed to choose age-bucket sales freely; the independent replay always uses first-expire-first-out (FEFO).

![V2 joint inventory planner](docs/dashboard-v2-planner.png)

Fixed replay uses 135 uninterrupted fully available seven-day evaluation series (945 store-product days). Zero initial and committed stock; three-day shelf life; one-day lead; capacity = max(0.1, 3 × seven-day mean preceding evaluation). Unitless weights: shortage 3, expiry/terminal 1, holding .05, order .02. First-day lead-time shortage is included. Capacity is conservatively enforced before new commitments; the LP is replanned every day.

| Policy | Modeled cost ↓ | Expired qty ↓ | Ending inventory | Unmet demand ↓ | Fill rate ↑ |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | 1,002.47 | 15.00 | 48.35 | 301.18 | 73.91% |
| Rolling mean | 977.11 | 1.73 | 42.08 | 301.32 | 73.90% |
| Quantile order-up-to | 802.25 | 14.18 | 42.56 | 236.03 | 79.56% |
| Stochastic LP | 1,047.80 | 5.23 | 20.62 | 332.31 | 71.22% |

**Honest outcome:** the quantile order-up-to policy had lowest modeled cost (802.25 versus rolling mean 977.11) and improved simulated availability. The stochastic LP had lower expiry and inventory than some policies but *worse overall modeled cost* under these assumptions; it remains an experimental constraint-planning tool. These are hypothetical costs, not currency, observed waste or field savings. The fully available cohort is selected and may not represent true demand under stockouts.

## Engineering architecture

```text
Pinned FreshRetailNet Parquet → schema/integrity validation and stable key sample
       ├─ development calibration → frozen pooled/series hourly priors
       ├─ new series initial history → series-specific prior adaptation only
       └─ causal prior-21-day temporal features
             ↓
     PyTorch causal dilated CNN: direct seven-horizon ordered quantiles
             ↓
     Development-only model selection and horizon-specific interval calibration
             ↓
     Series-disjoint official eval + masked recovery + paired bootstrap
             ↓
     Model weights, data artifacts, hash manifest, snapshot drift statistics
             ↓
     FastAPI snapshot inference → interactive seven-day forecast studio
                            └─ joint stochastic LP → independent FEFO replay

     Local retailer CSV → strict completeness/unit validation → shadow forecasts
                   → separately calibrated pilot report, no automatic orders
```

### Fixed chronological partition (development cohort)

| Phase | Dates |
|---|---|
| Recovery profile fitting | March 28–April 24, 2024 |
| Model training (all seven targets within window) | April 25–June 11 |
| Epoch and median blend selection | June 12–18 |
| Interval calibration | June 19–25 |
| Disjoint-series official evaluation | June 26–July 2 |

After cutoff, rolling-origin predictions use earlier recorded days but the model is not refitted. Only target calendar features are known in advance. The next snapshot date, July 3, is inferred using persisted weights and prior history, has no observed outcome, and is not counted in the test benchmark.

## Reproduce

```bash
# V2, including pinned download if raw parquet files are absent
python -m freshflow.advanced_train --download
python -m freshflow.advanced_replay
python -m freshflow.registry create
python -m freshflow.registry verify
python -m pytest -q
```

Only use trusted saved model artifacts. V2 uses PyTorch weights-only loading and verifies artifact SHA-256 hashes on initial load. The local unsigned manifest detects accidental changes, not malicious replacement of both files and manifest. V1 still uses joblib from trusted local artifacts. The raw parquet is deliberately excluded from the bundle.

Model monitoring computes population stability indexes (PSI) for past-volume scale, past-stockout fraction and past observed temperature, against calibration data. It also reports volume-sliced WAPE/coverage, training curves and model metadata. The monitoring is a static snapshot, not connected live production telemetry.

## Run a local pilot with your own records

A consenting bakery or canteen may export a local CSV using the contract in [PILOT.md](docs/PILOT.md). The workflow validates complete aligned dates, hourly availability, nonnegative recorded sales and stable units; fits local recovery profiles and separately calibrates empirical intervals, then reports shadow forecasts versus a rolling baseline. It does **not** generate physical purchase orders or upload data. The public model may not transfer to physical quantities or a different retail regime.

```bash
python -m freshflow.pilot examples/pilot_normalized_sample.csv --validate-only
python -m freshflow.pilot examples/pilot_normalized_sample.csv --output pilot-output
```

The example is an attributed single normalized source series from the development data, solely to verify format and pipeline; it is not a new retailer pilot.

## API highlights

| Endpoint | Functionality |
|---|---|
| GET /api/v2/health | Verified artifact readiness |
| GET /api/v2/report | Full held-out model results, selection trace, monitoring |
| GET /api/v2/registry | Model artifact hashes and metadata |
| GET /api/v2/series | Paginated anonymized series search |
| GET /api/v2/forecast/{series}?origin=YYYY-MM-DD | Seven-horizon benchmark or next-date actual inference |
| POST /api/v2/plan | Validated, constrained joint order optimization |
| GET /api/v2/replay | Fixed multi-day policy benchmark |
| GET /api/v2/replay/{series} | Daily replay details for eligible series |

## Verification status

- 54 automated Python tests passed, covering chronology, model training/quantile constraints, artifact integrity, benchmark recomputation, age-flow mass balance, capacity/lead-time, pilot contract and API.
- Chromium desktop/mobile browser workflow passed, including model inference, joint basket management, feasible and infeasible scenarios, zero capacity, legacy V1 and mobile overflow.
- Local real-data training, model inference and replay executed on CPU.
- [GitHub Actions](https://github.com/prannoychandola/FreshFlow-AI/actions/runs/50498439609) passed all 54 Python tests, full-cohort NumPy/PyTorch parity (42,000 forecast/interval values; maximum quantile error 6.97e-6), browser parity and Docker Compose HTTP smoke checks. The CI container used 164.4 MiB of its 512 MiB memory limit after the smoke test.
- Browser inference parity: 24 series × seven horizons × five forecast/interval values, maximum absolute difference 8.17e-6; LP objective agreement with SciPy HiGHS on five fixed cases (including eight products), infeasible capacity rejected. Desktop/mobile standalone smoke tests passed.
- Render deployed the actual FastAPI serving image on 19 December 2026; the public dashboard loaded the verified model bundle, produced a next-snapshot forecast and returned an inventory plan. Remote HTTP smoke also passed V1 model inference, all-series catalogue availability, historical and actual next-snapshot forecasts, two-product joint optimization, infeasible/oversized-request rejection and replay. The independent GitHub Pages demo remains available. No live retailer, POS connector, purchase execution, measured waste savings or enterprise authentication claimed.

See [test results](docs/V2-TEST-RESULTS.md), [methodology and limitations](docs/V2-PROTOCOL.md), [local CPU benchmark](docs/performance.json), and [V1 research baseline](docs/V1-README.md).

## Remaining field work

Before actual inventory decisions: obtain consented local point-of-sale records, physically meaningful cost/stock/expiry/lead times, review the local shadow results with the operator, test with a controlled pilot and monitor actual fill rate, expiry, supplier constraints and errors. Use new forward holdout data for any model tuning. Add service authentication, isolated tenant storage, deployment validation and live monitoring before exposing private stock data.

## License

Project code is available under the [MIT License](LICENSE). Dataset records and derived public-data artifacts remain subject to the upstream [FreshRetailNet-50K attribution and CC BY 4.0 terms](docs/DATASET.md); third-party libraries retain their own licenses.
