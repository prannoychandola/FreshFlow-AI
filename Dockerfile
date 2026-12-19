FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FRESHFLOW_RUNTIME=numpy
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY freshflow freshflow
COPY web web
COPY artifacts artifacts
COPY docs/demo/data/weights.json docs/demo/data/weights.json
RUN useradd --system --uid 10001 appuser && chmod -R a+rX /app
USER appuser
EXPOSE 8000
CMD ["sh","-c","exec python -m uvicorn freshflow.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 12"]
