# V2 verification

- Real source files verified against pinned SHA-256 hashes. V2 training on CPU completed all eight epochs, then evaluated 1,200 series outside the V1 test cohort and V2 development cohort.
- 52 Python tests passed (one dependency deprecation warning from test client); no failures. Includes original 32 tests and 20 V2 tests/parameterized cases.
- Multi-day replay completed on all 135 clean seven-day trajectories. Capacity and inventory mass balance verified numerically.
- Pilot CSV format and shadow reporting tested using the attributed, normalized development-series sample. It is not an actual retailer pilot.
- JavaScript syntax checks passed. Chromium desktop/mobile verified actual model inference, joint schedule, basket selector, zero capacity, rejected infeasible opening stock, nonzero shared capacity and daily order limit, legacy dashboard, and mobile viewport without horizontal page overflow.
- Local CPU inference profiling is in performance.json. This is an in-process diagnostic, not a public service benchmark.
- Docker build and remote GitHub CI not run. No production deployment, live inventory system or real commercial savings.
