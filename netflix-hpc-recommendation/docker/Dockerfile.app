# Web app / REST API image. Serves the models in /app/models with gunicorn.
# Build from the project root:  docker build -f docker/Dockerfile.app -t netflix-hpc-app .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=5000 \
    MODEL_DIR=/app/models \
    WEB_CONCURRENCY=2

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The app only needs hpc_training/hybrid_model.py (no MPI / numba at serving time).
COPY app/ ./app/
COPY hpc_training/__init__.py hpc_training/hybrid_model.py ./hpc_training/
# Trained artefacts are baked in so the image runs anywhere (ECS, Kubernetes).
# docker-compose mounts a fresh ./models over this directory.
COPY models/ ./models/

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:5000/health', timeout=4).status == 200 else 1)"

# --preload loads the models once and shares them between workers.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers ${WEB_CONCURRENCY} --preload --timeout 60 --access-logfile - app.app:app"]
