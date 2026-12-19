FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu && pip install --no-cache-dir -r requirements.txt
COPY freshflow freshflow
COPY web web
COPY artifacts artifacts
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["python","-m","uvicorn","freshflow.api:app","--host","0.0.0.0","--port","8000"]
