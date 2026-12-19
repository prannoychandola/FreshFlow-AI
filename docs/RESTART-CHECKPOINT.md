# Restart checkpoint — FreshFlow AI public release

V2 model and evaluation remain frozen. Source/model/artifacts pushed publicly to main as e9552803fc785b3a37ebc8c0a4748853fb2e202a (initial GitHub Actions Tests passed). The standalone browser demo is built in docs/demo with actual exported PyTorch inference on 24 pre-evaluation-selected series and the age-aware LP solved in a Web Worker. Historical origins are frozen; unscored July 3 is model inference without known actuals. At this initial checkpoint the full Python API was local for all 1,200 holdout series (superseded by the live deployment below). See BROWSER-DEMO.md for build and parity details.

Verified locally after resume: 52 Python tests, 840 forecast numerics (max absolute error 8.165e-6), five LP objective parity cases, infeasibility rejection, desktop/mobile interactive Chromium. No retraining/tuning.

Evaluation remains: 465,600 daily rows; 3,600 development series and 1,200 series disjoint from the V1/development cohorts; 5,007 clean day-ahead targets. CNN WAPE 30.28%, rolling mean 33.22%, raw-sales HGB 31.66%; coverage 80.23% at 80% nominal. Artificial masked recovery WAPE 37.65% → 22.43%. Quantile order-up-to scenario cost 802.25 versus rolling 977.11; LP 1047.80 (not the best). Normalized, hypothetical costs; no retailer pilot or commercial performance.

Deployment verified: https://prannoychandola.github.io/FreshFlow-AI/demo/ renders all benchmark metrics and runs seven-horizon model inference followed by a two-product LP with storage capacity 30 and daily order limit 10. Both commits passed GitHub Actions; release commit a48ccf5165a60f622bb229e25767c486c9becbad. Portfolio profile README updated to feature FreshFlow first.

Next: For new modeling, pre-register a fresh untouched holdout before improving FEFO-aware joint ordering. For real operation, gather consented retailer inventory, lead times, expiry, POS and physical costs; test in shadow mode and monitor safety before any orders. Docker build was unverified at that checkpoint (now verified).

## Final deployment checkpoint — December 19, 2026

Public full V1/V2 FastAPI service: https://freshflow-ai-live.onrender.com/. The original 1,200-series PyTorch model is unchanged; hosted NumPy/SciPy inference uses identical frozen weights. The separate GitHub Pages fallback remains at https://prannoychandola.github.io/FreshFlow-AI/demo/.

Serving implementation: 34d06e7615764c12b938736496a192ebe4e761e6. [Passing verification run](https://github.com/prannoychandola/FreshFlow-AI/actions/runs/50498439609): 54 Python tests, all 1,200 × 7 × 5 portable forecast values, five browser LP parity cases, real Docker Compose HTTP workflows (164.4 MiB / 512 MiB). Render deployed the same image on the free tier; public dashboard verified next-origin inference and planning; the full remote HTTP smoke script passed against Render. MIT code license added; upstream data attribution and license retained. Remaining field validation and production operational controls are unchanged.
