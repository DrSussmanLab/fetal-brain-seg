# syntax=docker/dockerfile:1

# ── Builder: install Python deps once (avoids duplicate torch from nnU-Net metadata) ──
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements-inference.txt requirements-nnunet-inference.txt ./
COPY nnUNet-master/ nnUNet-master/

RUN pip3 install --upgrade pip setuptools wheel && \
    pip3 install torch --index-url https://download.pytorch.org/whl/cu121 && \
    pip3 install -r requirements-nnunet-inference.txt && \
    pip3 install -r requirements-inference.txt && \
    pip3 install --no-deps ./nnUNet-master/ && \
    rm -rf nnUNet-master/ && \
    python3 -c "from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor; from nnunetv2.training.nnUNetTrainer.MyCustomTrainer import MyCustomTrainer" && \
    find /usr/local/lib/python3.10/dist-packages -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true && \
    find /usr/local/lib/python3.10/dist-packages -mindepth 2 -maxdepth 2 -type d -name tests -exec rm -rf {} + 2>/dev/null || true && \
    apt-get purge -y python3-dev && apt-get autoremove -y && rm -rf /var/lib/apt/lists/*

# ── Runtime: CUDA base + installed wheels + pipeline code/weights only ──
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

LABEL maintainer="Toronto Metropolitan University / SickKids"
LABEL description="Inference-only image for head_seg/entire_pipeline.py (fetal brain SSFP MRI)"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROJECT_ROOT=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages

WORKDIR ${PROJECT_ROOT}

COPY config.py .
COPY head_seg/entire_pipeline.py head_seg/entire_pipeline.py
COPY models/head/ /models/head/
COPY models/brain/ /models/brain/

ENV nnUNet_raw=/data/nnUNet_raw \
    nnUNet_preprocessed=/data/nnUNet_preprocessed \
    nnUNet_results=/data/nnUNet_results \
    NNUNET_RAW=/data/nnUNet_raw \
    NNUNET_PREPROCESSED=/data/nnUNet_preprocessed \
    NNUNET_RESULTS=/data/nnUNet_results \
    INFERENCE_INPUT_DIR=/data/input \
    OUTPUT_DIR=/data/outputs \
    HEAD_MODEL_PATH=/models/head \
    BRAIN_MODEL_PATH=/models/brain \
    DEVICE=cuda

RUN mkdir -p /data/input /data/outputs && \
    mkdir -p /app/models && \
    ln -sf /models/head /app/models/head && \
    ln -sf /models/brain /app/models/brain

VOLUME ["/data/input", "/data/outputs"]

COPY scripts/entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

RUN python3 -c "\
import config; \
import cv2, nibabel, torch; \
from pathlib import Path; \
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor; \
from nnunetv2.training.nnUNetTrainer.MyCustomTrainer import MyCustomTrainer; \
assert config.HEAD_MODEL_PATH == '/models/head'; \
assert config.INFERENCE_INPUT_DIR == '/data/input'; \
head = Path('/models/head'); \
brain = Path('/models/brain'); \
assert (head / 'dataset.json').is_file(), 'head: missing dataset.json'; \
assert (head / 'plans.json').is_file(), 'head: missing plans.json'; \
assert (head / 'fold_0' / 'checkpoint_final.pth').is_file(), 'head: missing fold_0/checkpoint_final.pth'; \
assert (brain / 'dataset.json').is_file(), 'brain: missing dataset.json'; \
assert (brain / 'plans.json').is_file(), 'brain: missing plans.json'; \
assert (brain / 'fold_0' / 'checkpoint_final.pth').is_file(), 'brain: missing fold_0/checkpoint_final.pth'; \
print('Pipeline dependencies and model weights OK')"

ENTRYPOINT ["/entrypoint.sh"]
CMD ["pipeline"]
