# Constrained edge-gateway container: 1 CPU core and 512 MB of RAM.
#
# Federated LightGBM vs. standard tree models (the abstract's efficiency claim):
#   docker build -t iomt-edge .
#   docker run --rm --cpus=1 --memory=512m -v "$(pwd)/results:/app/results" iomt-edge
#
# Older single-model edge profile:
#   docker run --rm --cpus=1 --memory=512m -v "$(pwd)/results:/app/results" iomt-edge python benchmarks/edge_profile.py

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    FLWR_TELEMETRY_ENABLED=0

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY benchmarks /app/benchmarks
COPY data /app/data
COPY data_processing /app/data_processing
COPY federated_learning /app/federated_learning
COPY dataset/processed /app/dataset/processed
COPY dataset/raw/WUSTL_EHMS_2020 /app/dataset/raw/WUSTL_EHMS_2020
COPY models/baseline /app/models/baseline
COPY models/federated /app/models/federated
COPY models/privacy_dp /app/models/privacy_dp

# Prepare the WUSTL-EHMS-2020 federated split at build time (outside the 512 MB run limit).
RUN python federated_learning/fl_data.py --datasets wustl_ehms

CMD ["python", "benchmarks/federated_efficiency.py"]
