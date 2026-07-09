import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import json
import shutil
import subprocess
import numpy as np
import nibabel as nib
from medpy.metric.binary import hd95
from scipy import stats

# =========================
# PATHS (EDIT THESE)
# =========================
DATASET_ID = config.BRAIN_DATASET_ID
DATASET_NAME = config.BRAIN_DATASET_NAME

RAW = os.path.join(config.NNUNET_RAW, DATASET_NAME)
PREPROCESSED = os.path.join(config.NNUNET_PREPROCESSED, DATASET_NAME)
RESULTS_BASE = os.path.join(config.NNUNET_RESULTS, DATASET_NAME)

TRAINER = "MyCustomTrainer"
CONFIG = "3d_fullres"

# =========================
# LOAD SPLITS
# =========================
splits_file = os.path.join(PREPROCESSED, "splits_final.json")

with open(splits_file, "r") as f:
    splits = json.load(f)

num_folds = len(splits)
print(f"Found {num_folds} folds")

# =========================
# LOOP OVER FOLDS
# =========================
all_dice = []
all_hd95 = []

for fold in range(num_folds):
    print(f"\n===== Fold {fold} =====")
    val_cases = splits[fold]["val"]

    # Step 1: Predict on full imagesTr
    pred_folder = os.path.join(RESULTS_BASE, f"fold_{fold}_val_preds")
    if not os.path.exists(pred_folder) or not all(
        os.path.exists(os.path.join(pred_folder, case + ".nii.gz")) for case in val_cases
    ):
        if os.path.exists(pred_folder):
            shutil.rmtree(pred_folder)
        os.makedirs(pred_folder)

        cmd = [
            "nnUNetv2_predict",
            "-d", DATASET_ID,
            "-i", os.path.join(RAW, "imagesTr"),
            "-o", pred_folder,
            "-f", str(fold),
            "-tr", TRAINER,
            "-c", CONFIG,
        ]
        print("Running prediction...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print("PREDICTION ERROR:", result.stderr)
            continue
        print("Prediction complete!")

    # Step 2: Filter — copy only val-case predictions to filtered folder
    filtered_pred_folder = os.path.join(RESULTS_BASE, f"fold_{fold}_filtered")
    os.makedirs(filtered_pred_folder, exist_ok=True)

    predicted_val_cases = []
    for case in val_cases:
        src = os.path.join(pred_folder, case + ".nii.gz")
        dst = os.path.join(filtered_pred_folder, case + ".nii.gz")
        if os.path.exists(src):
            if not os.path.exists(dst):
                shutil.copy(src, dst)
            predicted_val_cases.append(case)
        else:
            print(f"  Warning: Missing prediction for {case}, skipping.")

    if not predicted_val_cases:
        print(f"  No valid predictions for fold {fold}, skipping evaluation.")
        continue

    # Step 3: Build GT folder containing ONLY cases that were predicted
    gt_val_folder = os.path.join(RAW, f"labelsVal_fold{fold}")
    if os.path.exists(gt_val_folder):
        shutil.rmtree(gt_val_folder)
    os.makedirs(gt_val_folder)

    for case in predicted_val_cases:
        src = os.path.join(RAW, "labelsTr", case + ".nii.gz")
        dst = os.path.join(gt_val_folder, case + ".nii.gz")
        if os.path.exists(src):
            shutil.copy(src, dst)
        else:
            print(f"  Warning: GT label missing for {case}!")

    # Step 4: Verify GT and pred folders match exactly
    gt_files   = sorted(f for f in os.listdir(gt_val_folder)        if f.endswith(".nii.gz"))
    pred_files = sorted(f for f in os.listdir(filtered_pred_folder) if f.endswith(".nii.gz"))
    if gt_files != pred_files:
        print(f"  Mismatch between GT and pred files!")
        print(f"  GT:   {gt_files}")
        print(f"  Pred: {pred_files}")
        continue
    print(f"  GT and pred folders match: {len(gt_files)} cases.")

    # Step 5: Evaluate
    summary_file = os.path.join(filtered_pred_folder, "summary.json")
    if not os.path.exists(summary_file):
        cmd = [
            "nnUNetv2_evaluate_folder",
            gt_val_folder,
            filtered_pred_folder,
            "-djfile", os.path.join(RAW, "dataset.json"),
            "-pfile",  os.path.join(PREPROCESSED, "nnUNetPlans.json"),
        ]
        print("Running evaluation...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.returncode != 0:
            print("EVALUATION ERROR:", result.stderr)
            continue

    # Step 6: Collect nnUNet summary metrics
    if not os.path.exists(summary_file):
        print(f"  summary.json not created for fold {fold}, skipping.")
        continue





# =========================
# DETAILED PER-CLASS METRICS
# =========================
NUM_CLASSES = 3
CLASS_NAMES = ["background", "brain", "extraaxial_csf"]


def load_nifti(path):
    try:
        return nib.load(path).get_fdata()
    except nib.filebasedimages.ImageFileError:
        import tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".nii", delete=False)
        with open(path, "rb") as f_in:
            shutil.copyfileobj(f_in, tmp)
        tmp.close()
        data = nib.load(tmp.name).get_fdata()
        os.remove(tmp.name)
        return data


def dice_score(pred, gt):
    inter = np.sum((pred > 0) & (gt > 0))
    denom = np.sum(pred > 0) + np.sum(gt > 0)
    return (2.0 * inter / denom) if denom > 0 else np.nan


def iou_score(pred, gt):
    inter = np.sum((pred > 0) & (gt > 0))
    union = np.sum((pred > 0) | (gt > 0))
    return (inter / union) if union > 0 else np.nan


def sens_score(pred, gt):
    tp = np.sum((pred > 0) & (gt > 0))
    fn = np.sum((pred == 0) & (gt > 0))
    return tp / (tp + fn + 1e-8)


def spec_score(pred, gt):
    tn = np.sum((pred == 0) & (gt == 0))
    fp = np.sum((pred > 0) & (gt == 0))
    return tn / (tn + fp + 1e-8)


def prec_score(pred, gt):
    tp = np.sum((pred > 0) & (gt > 0))
    fp = np.sum((pred > 0) & (gt == 0))
    return tp / (tp + fp + 1e-8)


def hd95_score(pred, gt):
    if pred.sum() == 0 or gt.sum() == 0:
        return np.nan
    try:
        return hd95(pred.astype(np.uint8), gt.astype(np.uint8))
    except:
        return np.nan


def compute_metrics_per_class(pred, gt, num_classes=3):
    vals = []
    for c in range(num_classes):
        p = (pred == c).astype(np.uint8)
        t = (gt == c).astype(np.uint8)
        vals.append([
            dice_score(p, t),
            iou_score(p, t),
            sens_score(p, t),
            spec_score(p, t),
            prec_score(p, t),
            hd95_score(p, t),
        ])
    return np.array(vals)  # shape: (C, 6)


def extract_fold_metrics(summary):
    """Returns per-class metrics for this fold."""
    per_case = summary["metric_per_case"]
    per_class_vals = [[] for _ in range(NUM_CLASSES)]

    for case in per_case:
        pred_path = case["prediction_file"]
        gt_path   = case["reference_file"]
        if not os.path.exists(pred_path) or not os.path.exists(gt_path):
            continue

        pred = load_nifti(pred_path)
        gt   = load_nifti(gt_path)

        if pred.ndim > 3:
            pred = np.squeeze(pred)
        if gt.ndim > 3:
            gt = np.squeeze(gt)

        metrics = compute_metrics_per_class(pred, gt, NUM_CLASSES)
        for c in range(NUM_CLASSES):
            per_class_vals[c].append(metrics[c])

    per_class_vals = [np.array(v) for v in per_class_vals]

    fold_out = {}
    for c, cname in enumerate(CLASS_NAMES):
        arr = per_class_vals[c]
        if len(arr) == 0:
            fold_out[cname] = {k: np.nan for k in ["dice", "iou", "sens", "spec", "prec", "hd95"]}
        else:
            fold_out[cname] = {
                "dice": np.nanmean(arr[:, 0]),
                "iou":  np.nanmean(arr[:, 1]),
                "sens": np.nanmean(arr[:, 2]),
                "spec": np.nanmean(arr[:, 3]),
                "prec": np.nanmean(arr[:, 4]),
                "hd95": np.nanmean(arr[:, 5]),
            }
    return fold_out


# Accumulate per-class metrics across folds
all_fold_metrics = {
    cname: {"dice": [], "iou": [], "sens": [], "spec": [], "prec": [], "hd95": []}
    for cname in CLASS_NAMES
}

for fold in range(num_folds):
    # Re-use the filtered summary.json files written during the prediction loop above
    summary_path = os.path.join(RESULTS_BASE, f"fold_{fold}_filtered", "summary.json")

    if not os.path.exists(summary_path):
        print(f"  Warning: Missing summary for fold {fold}, skipping detailed metrics.")
        continue

    with open(summary_path, "r") as f:
        summary = json.load(f)

    fold_metrics = extract_fold_metrics(summary)

    print(f"\nFold {fold} (per-class):")
    for cname in CLASS_NAMES:
        m = fold_metrics[cname]
        print(
            f"  {cname:>16}: "
            f"Dice={m['dice']:.4f}, IoU={m['iou']:.4f}, "
            f"Sens={m['sens']:.4f}, Spec={m['spec']:.4f}, "
            f"Prec={m['prec']:.4f}, HD95={m['hd95']:.4f}"
        )

    for cname in CLASS_NAMES:
        m = fold_metrics[cname]
        for metric in ["dice", "iou", "sens", "spec", "prec", "hd95"]:
            all_fold_metrics[cname][metric].append(m[metric])

# =========================
# FINAL PER-CLASS RESULTS
# =========================
METRICS = ["dice", "iou", "sens", "spec", "prec", "hd95"]

print("\n" + "=" * 80)
print("FINAL CROSS-VALIDATION RESULTS (per class, 5 folds)")
print("=" * 80)

for cname in CLASS_NAMES:
    print(f"\n-- Class: {cname} --")
    for metric in METRICS:
        values = np.array(all_fold_metrics[cname][metric])
        mean = np.nanmean(values)
        std  = np.nanstd(values)
        print(f"  {metric:>8}: {mean:.4f} ± {std:.4f}")