# CPU serving and free hosting

**[Live FastAPI service](https://freshflow-ai-live.onrender.com/)** · [OpenAPI docs](https://freshflow-ai-live.onrender.com/docs) · [Instant browser fallback](https://prannoychandola.github.io/FreshFlow-AI/demo/)

Verified December 19, 2026: Render Docker deployment became live with the free 0.1 vCPU / 512 MiB tier and verified artifact readiness. The dashboard was opened and actual next-origin inference and planning exercised. The same stdlib HTTP smoke script passed against the public Render URL (V1/V2 forecast and catalogue, joint plan, infeasible/oversized input rejection and replay). [CI run](https://github.com/prannoychandola/FreshFlow-AI/actions/runs/50498439609) passed the 54-test suite, comparison of all 1,200 V2 series (42,000 values), browser forecast/LP parity, Docker build and real HTTP smoke tests; the container used 164.4 MiB / 512 MiB in CI. No paid compute was selected.

The original local Python application uses PyTorch to evaluate the trained
TemporalQuantileNet. The Docker image serves the **full V1 and V2 FastAPI API**
with a smaller NumPy/SciPy runtime. The V2 network uses the identical exported
trained tensors (1×1 projection, causal dilated convolutions, layer normalization,
exact GELU, shared horizon head, ordered quantiles and calibration). There is
no retraining or change in the benchmark metrics. V1 retains real scikit-learn
inference. All 1,200 V2 evaluation series and forecast origins are available;
the instant Pages fallback offers 24 series using client-side inference.

The runtime verifies the canonical artifact manifest and the additional JSON
weight export manifest before serving. The GitHub Actions tests compare every
portable tensor to the original PyTorch state dictionary and all 1,200 next-origin
forecast paths with the canonical runtime, using explicit numeric tolerances.
The serving image does not require PyTorch, PyArrow, a GPU or API keys.

## Run

    docker compose up --build --wait
    python scripts/smoke_container.py

Compose binds to localhost and caps the container at 512 MiB. The public
service uses the included free Render Docker configuration, one Uvicorn worker,
12 concurrent connections, a maximum 16 KiB request body, serialized planning
and a 20-second LP limit. The readiness endpoint is /api/v2/health.
The API is a public read-only benchmark and scenario planner. It accepts no
private retailer data or physical order execution. It does not provide
production authentication, persistence, live POS data or uptime guarantees.

When public compute is asleep or constrained, use the
[instant browser fallback](https://prannoychandola.github.io/FreshFlow-AI/demo/).
Free hosting has shared usage quotas and cold starts.

## Reproduction

    python -m pip install -r requirements-v2.txt
    python -m pytest -q -s
    node browser/test-parity.mjs

To regenerate the portable weight metadata after an intentional re-training,
run the training, replay and canonical manifest commands in the README, then
run the browser export. Do not update artifact hashes to bypass an integrity
failure. The two unsigned manifests detect accidental modification, not
malicious replacement of both the files and manifests.
