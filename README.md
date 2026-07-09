# Fetal Brain Segmentation and Biometry Pipeline

[![DOI](https://img.shields.io/badge/DOI-10.3389%2Ffnins.2026.1870124-blue)](https://doi.org/10.3389/fnins.2026.1870124)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-see%20LICENSE-lightgrey)](#license)

End-to-end deep learning pipeline for automated segmentation and biometry of the fetal brain from whole-body 3D SSFP MRI.

**Publication:**  Modarai Y, Lim A,Lo J, Wagner MW, Miller E, Vidarsson L, Ertl-Wagner B, Sussman D. *An end-to-end pipeline for automated fetal brain segmentation and biometry from 3D SSFP MRI.* Frontiers in Neuroscience (2026). [doi:10.3389/fnins.2026.1870124](https://doi.org/10.3389/fnins.2026.1870124)

## Quick Start (Docker, GPU)

```bash
mkdir -p data/input outputs
# copy your .nii / .nii.gz volumes into data/input/

docker pull ymodarai1/fetal-brain-seg:latest

docker run --rm --gpus all \
  -v "$(pwd)/data/input:/data/input:ro" \
  -v "$(pwd)/outputs:/data/outputs" \
  ymodarai1/fetal-brain-seg:latest
# outputs written to ./outputs/
```

Replace `ymodarai1/fetal-brain-seg:latest` with the actual published image name. No local Python, CUDA, or nnU-Net setup required — weights and the full inference environment are already baked into the image.

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Running Inference](#running-inference)
- [Docker (recommended)](#docker-recommended)
- [Local Python](#local-python)
- [Model Weights](#model-weights)
- [Training](#training)
- [Environment Variables](#environment-variables)
- [Data and Model Availability](#data-and-model-availability)
- [Citation](#citation)
- [License](#license)

## Overview

The pipeline consists of three stages:

1. **Head localization** — Tri-Attention nnU-Net extracts the fetal head from whole-body SSFP volumes
2. **Head circumference** — PCA-based reorientation and ellipse fitting on the optimal axial slice
3. **Multi-structure segmentation** — nnU-Net segments brain parenchyma and extraaxial CSF for volumetric biometry

```
SSFP MRI → Head Segmentation → ROI Crop → Brain Segmentation → Biometry
                ↓
         Head Circumference
```

The Tri-Attention head model combines ECA, ASPP, SE blocks, an attention gate, and deep supervision; each component is independently toggleable for ablation via `head_seg/ablation.py` (flags: `use_eca`, `use_aspp`, `use_se`, `use_attention_gate`, `deep_supervision`). See the paper for ablation results.

## Repository Structure

```
├── head_seg/           # Head localization, pipeline, ablation, evaluation
├── brain_seg/          # Brain parenchyma + CSF segmentation
├── nnUNet-master/      # nnU-Net v2 with custom Tri-Attention trainer
├── config.py           # Central configuration: loads .env vars, resolves
│                       # model/data paths, and exposes them as importable
│                       # constants used across head_seg/ and brain_seg/
├── models/             # Pre-trained nnU-Net weights (baked into Docker image)
├── .env.example        # Template for local paths
├── Dockerfile          # Inference-only image for head_seg/entire_pipeline.py
├── docker-compose.yml  # One-command pipeline execution
├── requirements.txt    # Full dependencies (training + evaluation)
├── requirements-inference.txt
└── requirements-nnunet-inference.txt  # Minimal deps for entire_pipeline.py
```

`.env` holds machine-specific paths and secrets; `config.py` is the single place those are read, validated, and turned into the constants the rest of the codebase imports. If you're changing a path, edit `.env` — not `config.py`.

## Running Inference

The entry point for end-to-end inference is `head_seg/entire_pipeline.py`. It accepts a single NIfTI volume or a directory of `.nii` / `.nii.gz` files, runs head localization → head circumference → brain segmentation, and writes masks plus a JSON summary.

**Outputs** (written to `--output`):

| File | Description |
|---|---|
| `{case}_head_mask.nii.gz` | Binary head segmentation |
| `{case}_brain_seg.nii.gz` | Multi-class brain labels (background, parenchyma, extraaxial CSF) |
| `pipeline_summary.json` | Per-case head circumference (mm), inference time, and optional Dice metrics |

**Sample `pipeline_summary.json`:**

```json
{
  "case_0000": {
    "head_circumference_mm": 187.4,
    "inference_time_sec": 42.1,
    "dice_head": 0.94,
    "dice_brain_parenchyma": 0.91,
    "dice_extraaxial_csf": 0.83
  }
}
```

`dice_*` fields are only populated when `--gt-dir` is provided; otherwise they're omitted.

**Expected performance:** roughly 30–60 seconds per case on GPU (Docker or local), depending on volume size; CPU inference (`DEVICE=cpu`) is significantly slower and mainly intended for environments without a CUDA GPU.

Two ways to run:

1. **[Docker](#docker-recommended)** — pre-built environment and weights; only input volumes required
2. **[Local Python](#local-python)** — install dependencies and run `entire_pipeline.py` directly

### Pipeline CLI

These arguments apply to both Docker (`pipeline ...`) and local (`python head_seg/entire_pipeline.py ...`):

| Argument | Default | Description |
|---|---|---|
| `--input` | `INFERENCE_INPUT_DIR` from `.env` | Input NIfTI file or directory |
| `--output` | `OUTPUT_DIR` from `.env` | Output directory for masks and summary JSON |
| `--head-model` | `HEAD_MODEL_PATH` | nnU-Net head model folder (`dataset.json`, `plans.json`, `fold_0/`) |
| `--brain-model` | `BRAIN_MODEL_PATH` | nnU-Net brain model folder |
| `--head-checkpoint` | `checkpoint_final.pth` | Checkpoint filename inside `fold_0/` for the head model |
| `--brain-checkpoint` | `checkpoint_final.pth` | Checkpoint filename inside `fold_0/` for the brain model |
| `--gt-dir` | `INFERENCE_GT_DIR` (optional) | Ground-truth labels directory for per-class Dice evaluation |

---

## Docker (recommended)

The published Docker image is **inference-only**: it ships `head_seg/entire_pipeline.py`, runtime dependencies, nnU-Net, and pre-trained weights baked in. Training scripts (`train.py`, `ablation.py`, etc.) are not included — training requires the [Local Python](#local-python) setup.

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (for GPU inference)
- Input NIfTI volumes (`.nii` or `.nii.gz`)

No repository clone or weights download needed — everything required is already in the published image.

### Pull and run (GPU)

```bash
mkdir -p data/input outputs
# copy volumes into data/input/

docker pull ymodarai1/fetal-brain-seg:latest

docker run --rm --gpus all \
  -v "$(pwd)/data/input:/data/input:ro" \
  -v "$(pwd)/outputs:/data/outputs" \
  ymodarai1/fetal-brain-seg:latest
```

On **Windows PowerShell**, use `${PWD}` instead of `$(pwd)` for volume mounts (see below).

**Windows PowerShell:**

```powershell
docker pull ymodarai1/fetal-brain-seg:latest

docker run --rm --gpus all `
  -v "${PWD}/data/input:/data/input:ro" `
  -v "${PWD}/outputs:/data/outputs" `
  ymodarai1/fetal-brain-seg:latest
```

If you're running via `docker-compose.yml` instead, point the `image:` field at `ymodarai1/fetal-brain-seg:latest` and run `docker compose up fetal-brain-pipeline` — this pulls rather than builds as long as no `build:` section is present or a matching local image doesn't already exist.

The container entrypoint runs `head_seg/entire_pipeline.py` when you pass `pipeline` (the default `CMD`). Default paths inside the image:

| Path | Purpose |
|---|---|
| `/data/input` | Input volumes (mount your data here) |
| `/data/outputs` | Pipeline outputs |
| `/models/head` | Head nnU-Net weights |
| `/models/brain` | Brain nnU-Net weights |

### Custom model weights

To override the weights baked into the image, mount alternate nnU-Net training folders and pass explicit paths:

```bash
docker run --rm --gpus all \
  -v "$(pwd)/data/input:/data/input:ro" \
  -v "$(pwd)/outputs:/data/outputs" \
  -v /path/to/custom/head:/models/head:ro \
  -v /path/to/custom/brain:/models/brain:ro \
  ymodarai1/fetal-brain-seg:latest \
  pipeline --input /data/input --output /data/outputs \
    --head-model /models/head --brain-model /models/brain
```

### Single case or extra flags

Pass any `entire_pipeline.py` flags after `pipeline`:

```bash
docker run --rm --gpus all \
  -v "$(pwd)/data/input:/data/input:ro" \
  -v "$(pwd)/outputs:/data/outputs" \
  ymodarai1/fetal-brain-seg:latest \
  pipeline \
    --input /data/input/case_0000.nii.gz \
    --output /data/outputs \
    --head-checkpoint checkpoint_final.pth \
    --brain-checkpoint checkpoint_final.pth
```

### CPU-only inference

```bash
docker compose up fetal-brain-pipeline-cpu
```

Or set `DEVICE=cpu` when running manually:

```bash
docker run --rm \
  -e DEVICE=cpu \
  -v "$(pwd)/data/input:/data/input:ro" \
  -v "$(pwd)/outputs:/data/outputs" \
  ymodarai1/fetal-brain-seg:latest
```

### Debug shell inside the container

```bash
docker run --rm -it --gpus all \
  -v "$(pwd)/data/input:/data/input:ro" \
  -v "$(pwd)/outputs:/data/outputs" \
  ymodarai1/fetal-brain-seg:latest shell
```

---

## Local Python

Run `head_seg/entire_pipeline.py` on your machine without Docker.

### Prerequisites

- Python 3.10+
- CUDA-capable GPU recommended (~24 GB VRAM for inference); CPU works but is much slower (`DEVICE=cpu` in `.env`)
- Pre-trained weights under `models/head/` and `models/brain/` (or paths in `.env`)

### Setup

```bash
cd /path/to/fetal-brain-seg   # repository root (contains config.py)

cp .env.example .env
```

Edit `.env` for local paths. Minimal example for inference:

```bash
HEAD_MODEL_PATH=./models/head
BRAIN_MODEL_PATH=./models/brain
INFERENCE_INPUT_DIR=./data/input
OUTPUT_DIR=./outputs
DEVICE=cuda
```

Install **inference** dependencies (matches the Docker image; no MONAI/MLflow needed for `entire_pipeline.py`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-nnunet-inference.txt
pip install -r requirements-inference.txt
pip install --no-deps -e nnUNet-master/
```

For training and evaluation scripts, also install `pip install -r requirements.txt`.

### Run inference

Single volume:

```bash
python head_seg/entire_pipeline.py \
  --input /path/to/case_0000.nii.gz \
  --output ./outputs
```

Directory of volumes:

```bash
python head_seg/entire_pipeline.py \
  --input ./data/input \
  --output ./outputs
```

Explicit model paths (defaults come from `.env` / `config.py`):

```bash
python head_seg/entire_pipeline.py \
  --input ./data/input \
  --output ./outputs \
  --head-model ./models/head \
  --brain-model ./models/brain
```

Optional evaluation against ground-truth labels:

```bash
python head_seg/entire_pipeline.py \
  --input ./data/input \
  --output ./outputs \
  --gt-dir ./data/labelsTr
```

**Windows PowerShell** (line continuation with backtick):

```powershell
python head_seg/entire_pipeline.py `
  --input .\data\input `
  --output .\outputs
```

## Model Weights

The published Docker image already includes pre-trained weights — nothing to download or configure. This section only applies if you're running [Local Python](#local-python) inference or building your own image from source.

Pre-trained weights live under `models/head/` and `models/brain/`. Inference uses `fold_0/checkpoint_final.pth` for each model.

**Building your own image:** `docker build` copies `models/head/` and `models/brain/` into the image. Both folders must contain `dataset.json`, `plans.json`, and `fold_0/checkpoint_final.pth` before building. Extra folds and training logs are excluded via `.dockerignore`.

**Local:** Point `HEAD_MODEL_PATH` and `BRAIN_MODEL_PATH` in `.env` to these folders (defaults: `./models/head` and `./models/brain`).

Expected nnU-Net folder layout:

```
models/head/                          # HEAD_MODEL_PATH
├── dataset.json
├── plans.json
└── fold_0/
    └── checkpoint_final.pth          # or checkpoint_best.pth

models/brain/                         # BRAIN_MODEL_PATH
├── dataset.json
├── plans.json
└── fold_0/
    └── checkpoint_final.pth
```

```
nnUNet_results/
├── Dataset401_HeadSeg/
│   └── MyCustomTrainer__nnUNetPlans__3d_fullres/
│       └── fold_0/
└── Dataset401_BrainSeg/
    └── nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/
        └── fold_0/
```

## Training

### Head segmentation (Tri-Attention nnU-Net)

```bash
# Convert data to nnU-Net format, then:
nnUNetv2_plan_and_preprocess -d 401 --verify_dataset_integrity
nnUNetv2_train 401 3d_fullres 0 -tr MyCustomTrainer
```

### Brain segmentation

```bash
python brain_seg/nnunet_setup.py   # convert custom data to nnU-Net format
nnUNetv2_plan_and_preprocess -d 401 --verify_dataset_integrity
nnUNetv2_train 401 3d_fullres 0 -tr nnUNetTrainer_100epochs
```

### Standalone Tri-Attention U-Net (MONAI)

```bash
python head_seg/train.py    # head segmentation baselines
python brain_seg/train.py   # brain segmentation baselines
python head_seg/ablation.py # ablation study
```

## Environment Variables

All paths are configured via `.env`. See `.env.example` for the full list. Key variables:

| Variable | Description |
|---|---|
| `NNUNET_RAW` | nnU-Net raw data directory |
| `NNUNET_PREPROCESSED` | nnU-Net preprocessed data |
| `NNUNET_RESULTS` | nnU-Net trained model outputs |
| `HEAD_MODEL_PATH` | Trained head segmentation model folder |
| `BRAIN_MODEL_PATH` | Trained brain segmentation model folder |
| `INFERENCE_INPUT_DIR` | Default input directory |
| `OUTPUT_DIR` | Default output directory |
| `HEAD_SEG_DATA_PATH` | Raw head training data |
| `BRAIN_SEG_DATA_PATH` | Raw brain training data |

## Data and Model Availability

Training data (84 fetal SSFP MRI cases) was acquired under REB approval and is **not publicly redistributable**. Pre-trained model weights are not included in this repository; researchers seeking access to weights for non-commercial research use should contact the corresponding author (see [Contact](#contact)). Requests are handled on a case-by-case basis in accordance with the governing REB protocols.

## Citation

If you use this code, please cite:

```bibtex
@article{lo2026pipeline,
  title={An end-to-end pipeline for automated fetal brain segmentation and biometry from 3D SSFP MRI},
  author={Modarai, Y and Lim, A and Lo, J and Wagner, M W and Miller, E and Vidarsson, L and Ertl-Wagner, B and Sussman, D},
  journal={Frontiers in Neuroscience},
  year={2026},
  doi={10.3389/fnins.2026.1870124}
}
```

## License

- Pipeline code (`head_seg/`, `brain_seg/`, `config.py`): see repository LICENSE
- `nnUNet-master/`: Apache 2.0 ([MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet))

## Acknowledgments
Thank you to all the co-authors, collaborators and the MFI Lab for making this research possible! 
Data acquired at The Hospital for Sick Children (REB# 1000062640). Processing at Toronto Metropolitan University (REB# 2018–398).

## Contact

For questions about the code or model weights, open a GitHub issue or contact the corresponding author listed on the [Frontiers article](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1870124/full).