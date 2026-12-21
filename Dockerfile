# Reproducible Constrained Edge Profiling Container (Step 4)
# Build: docker build -t iomt-edge-profile .
# Run:   docker run --rm --cpus=1 --memory=512m -v "$(pwd)/results:/app/results" iomt-edge-profile

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY benchmarks /app/benchmarks
COPY dataset/processed /app/dataset/processed
COPY models/baseline /app/models/baseline
COPY models/federated /app/models/federated
COPY models/privacy_dp /app/models/privacy_dp

CMD ["python", "benchmarks/edge_profile.py"]
