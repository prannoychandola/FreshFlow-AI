# V2 verification

- Real source files verified against pinned SHA-256 hashes. V2 training on CPU completed all eight epochs, then evaluated 1,200 series outside the V1 test cohort and V2 development cohort.
- 52 Python tests passed (one dependency deprecation warning from test client); no failures. Includes original 32 tests and 20 V2 tests/parameterized cases.
- Multi-day replay completed on all 135 clean seven-day trajectories. Capacity and inventory mass balance verified numerically.
- Pilot CSV format and shadow reporting tested using the attributed, normalized development-series sample. It is not an actual retailer pilot.
- JavaScript syntax checks passed. Chromium desktop/mobile verified actual model inference, joint schedule, basket selector, zero capacity, rejected infeasible opening stock, nonzero shared capacity and daily order limit, legacy dashboard, and mobile viewport without horizontal page overflow.
- Local CPU inference profiling is in performance.json. This is an in-process diagnostic, not a public service benchmark.
- At the original research checkpoint Docker build and remote CI were not run. This is superseded by the final deployment verification below. No live inventory system or commercial savings are claimed.

## Public deployment verification (19 December 2026)

- [GitHub Actions](https://github.com/prannoychandola/FreshFlow-AI/actions/runs/50498439609): 54 tests passed (one warning), including all 1,200 × 7 × 5 NumPy/PyTorch forecast values (max quantile error 6.9635e-6), browser forecast and LP parity, and Docker Compose build and real HTTP smoke. Container memory after smoke: 164.4 MiB of 512 MiB.
- [Public Render service](https://freshflow-ai-live.onrender.com/): deployed commit 34d06e7615764c12b938736496a192ebe4e761e6 on free Docker compute. Verified dashboard and actual next-origin inference/planning. Full remote smoke script passed V1 inference, 1,200 V2 series, historical and actual next-day inference, constrained joint plan, infeasible and oversized requests and replay.
- The [standalone browser fallback](https://prannoychandola.github.io/FreshFlow-AI/demo/) retains verified model inference and optimization for 24 series. The original PyTorch research model and benchmark are unchanged.
