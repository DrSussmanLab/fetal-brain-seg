"""
Central configuration for the fetal brain segmentation pipeline.

All paths and optional credentials are loaded from environment variables.
Copy `.env.example` to `.env` and adjust values for your local setup.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root (directory containing this file)
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{name}' is not set. "
            f"Copy .env.example to .env and configure your paths."
        )
    return value


def _optional(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _path(name: str, default: str = "") -> Path:
    raw = _optional(name, default)
    return Path(raw).expanduser() if raw else Path()


# ── nnU-Net standard directories ─────────────────────────────────────────────
NNUNET_RAW = _optional("NNUNET_RAW", str(_PROJECT_ROOT / "data" / "nnUNet_raw"))
NNUNET_PREPROCESSED = _optional(
    "NNUNET_PREPROCESSED", str(_PROJECT_ROOT / "data" / "nnUNet_preprocessed")
)
NNUNET_RESULTS = _optional(
    "NNUNET_RESULTS", str(_PROJECT_ROOT / "data" / "nnUNet_results")
)

# Export for nnU-Net (must be set before importing nnunetv2)
os.environ.setdefault("nnUNet_raw", NNUNET_RAW)
os.environ.setdefault("nnUNet_preprocessed", NNUNET_PREPROCESSED)
os.environ.setdefault("nnUNet_results", NNUNET_RESULTS)

# ── Dataset identifiers ────────────────────────────────────────────────────────
HEAD_DATASET_NAME = _optional("HEAD_DATASET_NAME", "Dataset401_HeadSeg")
BRAIN_DATASET_NAME = _optional("BRAIN_DATASET_NAME", "Dataset401_BrainSeg")
HEAD_DATASET_ID = _optional("HEAD_DATASET_ID", "401")
BRAIN_DATASET_ID = _optional("BRAIN_DATASET_ID", "401")

# ── Raw training data (custom folder layout) ───────────────────────────────────
HEAD_SEG_DATA_PATH = _optional(
    "HEAD_SEG_DATA_PATH", str(_PROJECT_ROOT / "data" / "head_segmentation")
)
BRAIN_SEG_DATA_PATH = _optional(
    "BRAIN_SEG_DATA_PATH", str(_PROJECT_ROOT / "data" / "brain_segmentation")
)

# ── Trained model folders ──────────────────────────────────────────────────────
HEAD_MODEL_PATH = _optional(
    "HEAD_MODEL_PATH",
    str(_PROJECT_ROOT / "models" / "head"),
)
BRAIN_MODEL_PATH = _optional(
    "BRAIN_MODEL_PATH",
    str(_PROJECT_ROOT / "models" / "brain"),
)

# ── Inference / evaluation ─────────────────────────────────────────────────────
INFERENCE_INPUT_DIR = _optional(
    "INFERENCE_INPUT_DIR",
    str(Path(NNUNET_RAW) / HEAD_DATASET_NAME / "imagesTr"),
)
INFERENCE_GT_DIR = _optional(
    "INFERENCE_GT_DIR",
    str(Path(NNUNET_RAW) / BRAIN_DATASET_NAME / "labelsTr"),
)
OUTPUT_DIR = _optional("OUTPUT_DIR", str(_PROJECT_ROOT / "outputs"))

# ── Evaluation artifacts (optional) ────────────────────────────────────────────
BASELINE_ROOT = _optional("BASELINE_ROOT", str(_PROJECT_ROOT / "data" / "baseline_outputs"))
BASELINE_JSON = _optional("BASELINE_JSON", "")
SKULLSTRIP_RESULTS_DIR = _optional(
    "SKULLSTRIP_RESULTS_DIR", str(_PROJECT_ROOT / "data" / "skullstrip_results")
)
FETAL_BET_PREDS_DIR = _optional("FETAL_BET_PREDS_DIR", "")
MONAI_FBS_PREDS_DIR = _optional("MONAI_FBS_PREDS_DIR", "")

# ── External tools (optional, for baseline comparisons) ──────────────────────
FSLDIR = _optional("FSLDIR", "")
ROBEX_DIR = _optional("ROBEX_DIR", "")

# ── Experiment tracking (optional) ─────────────────────────────────────────────
MLFLOW_TRACKING_URI = _optional("MLFLOW_TRACKING_URI", "")
MLFLOW_EXPERIMENT_HEAD = _optional("MLFLOW_EXPERIMENT_HEAD", "FetalHeadSegmentation")
MLFLOW_EXPERIMENT_BRAIN = _optional("MLFLOW_EXPERIMENT_BRAIN", "FetalMultiSegmentation_Evaluation")

# ── Compute ────────────────────────────────────────────────────────────────────
DEVICE = _optional("DEVICE", "cuda")
