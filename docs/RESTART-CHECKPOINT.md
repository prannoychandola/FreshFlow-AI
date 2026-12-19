# Restart checkpoint — FreshFlow AI 0.2.0

Status: complete, tested local research release. Stop here; do not duplicate completed work. Use this release archive as the source of truth if the scratch environment is gone.

- V1 remains available at /v1. V2 is the root dashboard.
- V2 data and model artifacts are in artifacts/v2/. Hash manifest verified with `python -m freshflow.registry verify`.
- V2 trained on 3,600 development series, evaluated on 1,200 new series disjoint from the viewed V1 cohort. 465,600 daily rows; 5,007 clean day-ahead targets. Temporal CNN WAPE 30.28%, rolling mean 33.22%, raw-sales HGB 31.66%; interval coverage 80.23%. Artificial masked recovery WAPE 37.65% → 22.43%.
- Seven-day FEFO replay on 135 uninterrupted clean series, 945 days: quantile order-up-to modeled cost 802.25, rolling mean 977.11; stochastic LP 1047.80 (not the best policy). All values are hypothetical normalized scenarios.
- 52 Python tests passed, plus Chromium desktop/mobile smoke. Saved-model inference, multi-product constrained LP, local CSV pilot schema/shadow mode, artifact integrity and snapshot drift monitoring completed.
- Reproduce with README.md. PyTorch CPU install via requirements-v2.txt. Source data is not bundled; pinned downloader is provided. The package includes trained model and derived data so local dashboard runs without source download.
- No live retailer, production/SLA, Docker execution, remote CI, public deployment, or GitHub creation has occurred. Do not claim those.

## Next work when explicitly resumed

1. Prepare a compact public GitHub repository and deployment plan, checking free hosting resource limits for PyTorch; use a clearly labeled benchmark-only static preview if free serving cannot support actual inference. Do not imply static replay is a live trained-model service.
2. Obtain user approval/credentials for creating or publishing a repo and external hosting where needed. No paid service without explicit permission.
3. For further modeling, pre-register a fresh holdout (additional disjoint series/forward dates) before tuning; the V2 holdout has now been viewed. Consider extending direct forecasts and robust/FEFO-constrained ordering only against new evaluation data. Do not tune to V2 test outcomes.
4. For field validation, use the local pilot contract with a consenting bakery/canteen and gather actual inventory, expiry and supplier data. No physical purchase orders until validated.

Current release is intentionally a checkpoint, not unfinished code.
