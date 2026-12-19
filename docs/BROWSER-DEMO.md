# Standalone browser release

The Pages build is an actual client-side ML application, not a mock API. It is the immediate fallback for the [full public FastAPI service](https://freshflow-ai-live.onrender.com/). No network calls are made outside its own static assets during inference/planning. Start it locally from the repository with:

```sh
python -m http.server 8765 --directory docs
# http://127.0.0.1:8765/demo/
node browser/test-parity.mjs
```

- 24 evaluation series are selected deterministically by descending pre-June-26 observed mean. The aggregate research results use the entire 1,200-series cohort. Selection does not use future errors.
- The JS runtime performs the saved PyTorch architecture's 1×1 projection, three causal dilated convolutions, per-timestep LayerNorm, GELU residuals, last-state/mean pooling, shared horizon head, positive ordered quantiles, local rescaling, validation blend and margin calibration. Python exports frozen float weights and 21-day normalized input histories; no retraining in the browser. Historical origins use benchmark data; next unscored origin is computed on demand.
- The continuous LP uses javascript-lp-solver **1.2.0**, a zero-dependency solver with the Unlicense, bundled locally in `docs/demo/vendor/`. The upstream repository is https://github.com/JWally/jsLPSolver and package is https://www.npmjs.com/package/javascript-lp-solver/v/1.2.0. A Web Worker isolates optimization; 25-second timeout returns a clear error. Every constraint and objective is recomputed before showing results. Equal-cost alternate schedules may differ.
- Not equivalent to a full-service deployment: 24 series vs 1,200 in the live and local Python service, no authenticated API, no live input stream or commercial data upload. Zero backend server requirements; all client-side operations use the public normalized test snapshot.
- CC BY 4.0 data attribution: [Dingdong Inc., FreshRetailNet-50K](DATASET.md). No endorsement implied.

## Reproduce the export and verify

With Python dependencies installed and frozen artifacts present, run:

```sh
python -m scripts.build_browser
node browser/test-parity.mjs
python -m pytest -q
# Optional Chromium smoke (with playwright and Chromium installed):
python scripts/smoke_static.py
```

The source template and export scripts are tracked separately from generated Pages assets. Vendored solver is unchanged except removal of its source-map reference, and its license is bundled.

## Local verification

These original browser verification results remain valid. The later [deployment CI](https://github.com/prannoychandola/FreshFlow-AI/actions/runs/50498439609) passed 54 Python tests including full-cohort Python runtime parity, and all the browser checks.

- Python: 52 tests passed.
- JS prediction parity: 840 numerical values (24 × 7 × 5), maximum absolute error 8.165e-6, maximum error normalized by max(1, |reference|) 6.749e-7.
- JS planner: five fixed scenarios match Python SciPy HiGHS to relative objective tolerance 1e-5, including eight products, shared capacity, order limits, shelf life 1–4, lead time 0–2, positive opening stock and zero-capacity feasibility. Impossible opening stock/capacity rejected.
- Chromium 1440px and 390px: live model inference, two-product constrained plan, switching historical origins, no horizontal overflow or page errors.
- No separate real-world validation, live demand, actual waste savings, or production service guarantee.
