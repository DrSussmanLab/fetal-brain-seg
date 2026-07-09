import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import json
import numpy as np
import nibabel as nib
from medpy.metric.binary import hd95
from scipy import stats


NUM_CLASSES = 3
CLASS_NAMES = ["background", "brain", "extraaxial_csf"]


def load_nifti(path):
    try:
        img = nib.load(path)
        return img.get_fdata(), img.header.get_zooms()[:3]
    except nib.filebasedimages.ImageFileError:
        import shutil, tempfile
        tmp = tempfile.NamedTemporaryFile(suffix=".nii", delete=False)
        with open(path, "rb") as f_in:
            shutil.copyfileobj(f_in, tmp)
        tmp.close()
        img = nib.load(tmp.name)
        data = img.get_fdata()
        spacing = img.header.get_zooms()[:3]
        os.remove(tmp.name)
        return data, spacing


def compute_volume_litres(mask, voxel_dims):
    """Volume of a binary mask in litres."""
    voxel_vol_mm3 = float(np.prod(voxel_dims))
    return float(np.sum(mask)) * voxel_vol_mm3 / 1_000_000.0  # mm³ → L


def compute_volume_difference_per_class(pred_np, gt_np, voxel_dims, num_classes):
    """
    Returns absolute % volume difference per class.
    0.0 when GT volume is zero (nothing to compare against).
    """
    vol_diffs = []
    for c in range(num_classes):
        pred_mask = (pred_np == c).astype(np.float32)
        gt_mask   = (gt_np   == c).astype(np.float32)

        pred_vol = compute_volume_litres(pred_mask, voxel_dims)
        gt_vol   = compute_volume_litres(gt_mask,   voxel_dims)

        if gt_vol == 0:
            vol_diffs.append(0.0)
        else:
            vol_diffs.append(abs(pred_vol - gt_vol) / gt_vol * 100.0)
    return vol_diffs  # length = num_classes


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


def compute_metrics_per_class(pred, gt, spacing, num_classes=3):
    # Volume differences for all classes at once
    vol_diffs = compute_volume_difference_per_class(pred, gt, spacing, num_classes)

    vals = []
    for c in range(num_classes):
        p = (pred == c).astype(np.uint8)
        t = (gt   == c).astype(np.uint8)
        vals.append([
            dice_score(p, t),
            iou_score(p, t),
            sens_score(p, t),
            spec_score(p, t),
            prec_score(p, t),
            hd95_score(p, t),
            vol_diffs[c],       # abs % volume difference
        ])
    return np.array(vals)  # shape: (C, 7)


def extract_fold_metrics(summary):
    """Returns per-class metrics for this fold."""
    per_case = summary["metric_per_case"]
    per_class_vals = [[] for _ in range(NUM_CLASSES)]

    for case in per_case:
        pred_path = case["prediction_file"]
        gt_path   = case["reference_file"]
        if not os.path.exists(pred_path) or not os.path.exists(gt_path):
            continue

        pred, spacing = load_nifti(pred_path)
        gt,   _       = load_nifti(gt_path)

        if pred.ndim > 3:
            pred = np.squeeze(pred)
        if gt.ndim > 3:
            gt = np.squeeze(gt)

        metrics = compute_metrics_per_class(pred, gt, spacing, NUM_CLASSES)
        for c in range(NUM_CLASSES):
            per_class_vals[c].append(metrics[c])

    per_class_vals = [np.array(v) for v in per_class_vals]

    nan_dict = {k: np.nan for k in ["dice", "iou", "sens", "spec", "prec", "hd95", "voldiff_pct"]}
    fold_out = {}
    for c, cname in enumerate(CLASS_NAMES):
        arr = per_class_vals[c]
        if len(arr) == 0:
            fold_out[cname] = nan_dict.copy()
        else:
            fold_out[cname] = {
                "dice":       np.nanmean(arr[:, 0]),
                "iou":        np.nanmean(arr[:, 1]),
                "sens":       np.nanmean(arr[:, 2]),
                "spec":       np.nanmean(arr[:, 3]),
                "prec":       np.nanmean(arr[:, 4]),
                "hd95":       np.nanmean(arr[:, 5]),
                "voldiff_pct": np.nanmean(arr[:, 6]),
            }
    return fold_out


# =========================
# MAIN LOOP
# =========================
DATASET_NAME = config.BRAIN_DATASET_NAME
BASE_RESULTS = os.path.join(config.NNUNET_RESULTS, DATASET_NAME)

FOLDS = [0, 1, 2, 3, 4]

METRICS = ["dice", "iou", "sens", "spec", "prec", "hd95", "voldiff_pct"]

all_fold_metrics = {
    cname: {m: [] for m in METRICS}
    for cname in CLASS_NAMES
}

for fold in FOLDS:
    summary_path = os.path.join(
        BASE_RESULTS,
        f"MyCustomTrainer__nnUNetPlans__3d_fullres/fold_{fold}/validation/summary.json"
    )

    if not os.path.exists(summary_path):
        print(f"⚠️ Missing summary for fold {fold}")
        continue

    with open(summary_path, "r") as f:
        summary = json.load(f)

    fold_metrics = extract_fold_metrics(summary)

    print(f"\nFold {fold}:")
    for cname in CLASS_NAMES:
        m = fold_metrics[cname]
        print(
            f"  {cname:>16}: "
            f"Dice={m['dice']:.4f}, IoU={m['iou']:.4f}, "
            f"Sens={m['sens']:.4f}, Spec={m['spec']:.4f}, Prec={m['prec']:.4f}, "
            f"HD95={m['hd95']:.4f}, VolDiff={m['voldiff_pct']:.2f}%"
        )

    for cname in CLASS_NAMES:
        for metric in METRICS:
            all_fold_metrics[cname][metric].append(fold_metrics[cname][metric])


# =========================
# FINAL RESULTS (per class, per metric)
# =========================
METRIC_LABELS = {
    "dice":        "Dice",
    "iou":         "IoU",
    "sens":        "Sensitivity",
    "spec":        "Specificity",
    "prec":        "Precision",
    "hd95":        "HD95 (mm)",
    "voldiff_pct": "Vol Diff (%)",
}

print("\n" + "=" * 80)
print("FINAL CROSS-VALIDATION RESULTS (per class, 5 folds)")
print("=" * 80)

for cname in CLASS_NAMES:
    print(f"\n-- Class: {cname} --")
    for metric, label in METRIC_LABELS.items():
        values = np.array(all_fold_metrics[cname][metric])
        mean = np.nanmean(values)
        std  = np.nanstd(values)
        print(f"  {label:>14}: {mean:.4f} ± {std:.4f}")