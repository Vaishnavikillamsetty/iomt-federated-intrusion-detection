# PURPOSE: Puts the website and the backend into one image, so the project starts with one command.
# HOW:     Stage 1 builds the website (React) into plain files.
#          Stage 2 has Python, the backend, the saved models and the website files.
# USED BY: compose.yaml (your own computer) and render.yaml (the public web link).
# NOTE:    The Dockerfile in the main folder is a different one. It is only for the edge speed test.

# ----- Stage 1: the website -----
FROM node:22-slim AS website
WORKDIR /website
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# "development" adds the demo login buttons. Use it only on your own computer.
ARG WEBSITE_MODE=production
ENV VITE_API_BASE_URL=same-origin
RUN npx vite build --mode "$WEBSITE_MODE"

# ----- Stage 2: the backend with the website files -----
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
# LightGBM needs libgomp1.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# Safe by default: the public demo passwords do not work unless compose.yaml switches them on.
ENV IOMT_ENV=production
WORKDIR /app
COPY docker/requirements.txt docker/requirements.txt
RUN pip install --no-cache-dir -r docker/requirements.txt
COPY backend backend
COPY data_processing data_processing
COPY models/multi models/multi
COPY models/fedlgbm models/fedlgbm
COPY results results
COPY dataset/processed dataset/processed
COPY dataset/raw/WUSTL_EHMS_2020 dataset/raw/WUSTL_EHMS_2020
COPY docker/website_server.py docker/website_server.py
COPY --from=website /website/dist website
RUN useradd --no-create-home appuser
USER appuser
EXPOSE 8080
CMD ["python", "docker/website_server.py"]
