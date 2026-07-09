#!/usr/bin/env python3
"""
End-to-end fetal brain segmentation and biometry pipeline.

Stages:
  1. Head localization (Tri-Attention nnU-Net)
  2. Head circumference estimation (ellipse fitting)
  3. Brain parenchyma + extraaxial CSF segmentation (nnU-Net)

Associated publication:
  An end-to-end pipeline for automated
  fetal brain segmentation and biometry from 3D SSFP MRI.
  Frontiers in Neuroscience (2026). doi:10.3389/fnins.2026.1870124
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

# Ensure project root is on path for config import
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config

DEFAULT_HEAD_MODEL_PATH = Path(config.HEAD_MODEL_PATH)
DEFAULT_BRAIN_MODEL_PATH = Path(config.BRAIN_MODEL_PATH)

NUM_CLASSES = 3
CLASS_NAMES = ["background", "brain", "extraaxial_csf"]
DEVICE = "cuda" if torch.cuda.is_available() and config.DEVICE != "cpu" else "cpu"


def load_nifti(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a NIfTI volume and return (data, spacing)."""
    path = str(path)
    try:
        img = nib.load(path)
    except nib.filebasedimages.ImageFileError:
        import shutil
        import tempfile

        tmp = tempfile.NamedTemporaryFile(suffix=".nii", delete=False)
        with open(path, "rb") as f_in:
            shutil.copyfileobj(f_in, tmp)
        tmp.close()
        img = nib.load(tmp.name)
        data = img.get_fdata()
        spacing = img.header.get_zooms()[:3]
        os.remove(tmp.name)
        return data, spacing

    return img.get_fdata(), img.header.get_zooms()[:3]


def save_nifti(data: np.ndarray, reference_path: str | Path, output_path: str | Path) -> None:
    ref = nib.load(str(reference_path))
    out = nib.Nifti1Image(data.astype(np.float32), ref.affine, ref.header)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(output_path))


def crop_to_head_roi(image: np.ndarray, head_pred: np.ndarray, margin: int = 10):
    coords = np.argwhere(head_pred > 0)
    if coords.shape[0] == 0:
        return image, None

    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)

    z_min = max(z_min - margin, 0)
    y_min = max(y_min - margin, 0)
    x_min = max(x_min - margin, 0)
    z_max = min(z_max + margin, image.shape[1])
    y_max = min(y_max + margin, image.shape[2])
    x_max = min(x_max + margin, image.shape[3])

    cropped = image[:, z_min:z_max, y_min:y_max, x_min:x_max]
    bbox = (z_min, z_max, y_min, y_max, x_min, x_max)
    return cropped, bbox


def restore_to_full(seg_cropped: np.ndarray, bbox, original_shape: tuple) -> np.ndarray:
    if bbox is None:
        return seg_cropped

    full = np.zeros(original_shape, dtype=seg_cropped.dtype)
    z_min, z_max, y_min, y_max, x_min, x_max = bbox
    full[z_min:z_max, y_min:y_max, x_min:x_max] = seg_cropped
    return full


def ellipse_circumference(a: float, b: float) -> float:
    """Ramanujan's second approximation for ellipse perimeter."""
    h = ((a - b) ** 2) / ((a + b) ** 2)
    return math.pi * (a + b) * (1 + (3 * h) / (10 + math.sqrt(4 - 3 * h)))


def compute_head_circumference(head_pred_3d: np.ndarray, spacing) -> float | None:
    best_area = 0
    best_slice = None
    for i in range(head_pred_3d.shape[0]):
        slc = (head_pred_3d[i] > 0).astype(np.uint8)
        area = np.count_nonzero(slc)
        if area > best_area:
            best_area = area
            best_slice = slc

    if best_slice is None or best_area == 0:
        return None

    contours, _ = cv2.findContours(best_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5:
        return None

    (center, axes, _angle) = cv2.fitEllipse(largest)
    _cx, _cy = center
    axis_major, axis_minor = axes
    a = (axis_major / 2) * spacing[1]
    b = (axis_minor / 2) * spacing[2]
    return ellipse_circumference(a, b)


def build_predictors(
    head_model_path: str,
    brain_model_path: str,
    head_checkpoint: str = "checkpoint_final.pth",
    brain_checkpoint: str = "checkpoint_final.pth",
):
    head_predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=(DEVICE == "cuda"),
        device=torch.device(DEVICE),
    )
    head_predictor.initialize_from_trained_model_folder(
        head_model_path, use_folds=(0,), checkpoint_name=head_checkpoint
    )

    brain_predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=(DEVICE == "cuda"),
        device=torch.device(DEVICE),
    )
    brain_predictor.initialize_from_trained_model_folder(
        brain_model_path, use_folds=(0,), checkpoint_name=brain_checkpoint
    )
    return head_predictor, brain_predictor


def run_full_pipeline(
    nifti_path: str | Path,
    head_predictor: nnUNetPredictor,
    brain_predictor: nnUNetPredictor,
) -> dict:
    img, spacing = load_nifti(nifti_path)
    img = img[None].astype(np.float32)
    properties = {"spacing": list(spacing)}

    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.time()

    head_pred = head_predictor.predict_single_npy_array(img, properties, None, None, False)
    hc_mm = compute_head_circumference(head_pred, spacing)
    cropped_img, bbox = crop_to_head_roi(img, head_pred, margin=10)
    seg_pred_crop = brain_predictor.predict_single_npy_array(
        cropped_img, properties, None, None, False
    )
    seg_pred = restore_to_full(seg_pred_crop, bbox, head_pred.shape)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start
    peak_mem = (
        torch.cuda.max_memory_allocated() / (1024**3) if DEVICE == "cuda" else None
    )

    return {
        "head_mask": head_pred,
        "segmentation": seg_pred,
        "head_circumference_mm": hc_mm,
        "inference_time_sec": elapsed,
        "peak_gpu_memory_gb": peak_mem,
        "spacing": spacing,
    }


def collect_inputs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(input_path.glob("*.nii.gz")) + sorted(input_path.glob("*.nii"))
        return files
    raise FileNotFoundError(f"Input path not found: {input_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetal brain segmentation and biometry pipeline (SSFP MRI)"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(config.INFERENCE_INPUT_DIR),
        help="Input NIfTI file or directory of volumes",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(config.OUTPUT_DIR),
        help="Directory for segmentation outputs and summary JSON",
    )
    parser.add_argument(
        "--head-model",
        type=Path,
        default=DEFAULT_HEAD_MODEL_PATH,
        help=f"Path to trained head segmentation nnU-Net model folder (default: {DEFAULT_HEAD_MODEL_PATH})",
    )
    parser.add_argument(
        "--brain-model",
        type=Path,
        default=DEFAULT_BRAIN_MODEL_PATH,
        help=f"Path to trained brain segmentation nnU-Net model folder (default: {DEFAULT_BRAIN_MODEL_PATH})",
    )
    parser.add_argument(
        "--head-checkpoint",
        type=str,
        default="checkpoint_final.pth",
        help="Checkpoint filename inside fold_0/ for the head model (e.g. checkpoint_best.pth)",
    )
    parser.add_argument(
        "--brain-checkpoint",
        type=str,
        default="checkpoint_final.pth",
        help="Checkpoint filename inside fold_0/ for the brain model (e.g. checkpoint_best.pth)",
    )
    parser.add_argument(
        "--gt-dir",
        type=Path,
        default=None,
        help="Optional ground-truth labels directory for evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gt_dir = args.gt_dir or (Path(config.INFERENCE_GT_DIR) if config.INFERENCE_GT_DIR else None)

    if not args.head_model.exists():
        sys.exit(f"Head model not found: {args.head_model}")
    if not args.brain_model.exists():
        sys.exit(f"Brain model not found: {args.brain_model}")

    args.output.mkdir(parents=True, exist_ok=True)
    inputs = collect_inputs(args.input)
    if not inputs:
        sys.exit(f"No NIfTI files found in {args.input}")

    print(f"Device: {DEVICE}")
    print(f"Loading models from:\n  Head:  {args.head_model}\n  Brain: {args.brain_model}")
    head_predictor, brain_predictor = build_predictors(
        str(args.head_model),
        str(args.brain_model),
        head_checkpoint=args.head_checkpoint,
        brain_checkpoint=args.brain_checkpoint,
    )

    results = []
    for nifti_path in inputs:
        case_id = nifti_path.name.replace("_0000.nii.gz", "").replace("_0000.nii", "")
        case_id = case_id.replace(".nii.gz", "").replace(".nii", "")

        out = run_full_pipeline(nifti_path, head_predictor, brain_predictor)

        head_out = args.output / f"{case_id}_head_mask.nii.gz"
        seg_out = args.output / f"{case_id}_brain_seg.nii.gz"
        save_nifti(out["head_mask"], nifti_path, head_out)
        save_nifti(out["segmentation"], nifti_path, seg_out)

        hc = out["head_circumference_mm"]
        hc_str = f"{hc:.2f} mm" if hc is not None else "N/A"
        print(
            f"{nifti_path.name} → time: {out['inference_time_sec']:.2f}s | "
            f"head circumference: {hc_str}"
        )

        entry = {
            "case_id": case_id,
            "input": str(nifti_path),
            "head_mask": str(head_out),
            "segmentation": str(seg_out),
            "head_circumference_mm": None if hc is None else float(hc),
            "inference_time_sec": float(out["inference_time_sec"]),
            "peak_gpu_memory_gb": (
                None
                if out["peak_gpu_memory_gb"] is None
                else float(out["peak_gpu_memory_gb"])
            ),
        }

        if gt_dir and gt_dir.exists():
            gt_path = gt_dir / f"{case_id}.nii.gz"
            if not gt_path.exists():
                gt_path = gt_dir / f"{case_id}.nii"
            if gt_path.exists():
                gt, _ = load_nifti(gt_path)
                pred = out["segmentation"]
                if pred.ndim > 3:
                    pred = np.squeeze(pred)
                if gt.ndim > 3:
                    gt = np.squeeze(gt)
                entry["metrics"] = {
                    cname: {
                        "dice": float(
                            2 * np.sum((pred == c) & (gt == c))
                            / (np.sum(pred == c) + np.sum(gt == c) + 1e-8)
                        )
                        for cname, c in zip(CLASS_NAMES, range(NUM_CLASSES))
                    }
                }

        results.append(entry)

    summary_path = args.output / "pipeline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    times = [r["inference_time_sec"] for r in results]
    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Cases processed: {len(results)}")
    print(f"Avg inference time: {np.mean(times):.2f} ± {np.std(times):.2f} sec")
    valid_hc = [r["head_circumference_mm"] for r in results if r["head_circumference_mm"]]
    if valid_hc:
        print(f"Avg head circumference: {np.mean(valid_hc):.2f} ± {np.std(valid_hc):.2f} mm")
    print(f"Results saved to: {args.output}")
    print(f"Summary JSON: {summary_path}")


if __name__ == "__main__":
    main()
