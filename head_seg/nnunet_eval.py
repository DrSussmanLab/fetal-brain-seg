import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import json
import numpy as np
import nibabel as nib
from medpy.metric.binary import hd95

# =========================
# LOAD NIFTI (robust)
# =========================
def load_nifti(path):
    try:
        return nib.load(path).get_fdata()
    except nib.filebasedimages.ImageFileError:
        # File has .gz extension but isn't actually gzipped — try as plain .nii
        import gzip, shutil, tempfile
        tmp = tempfile.NamedTemporaryFile(suffix='.nii', delete=False)
        with open(path, 'rb') as f_in:
            shutil.copyfileobj(f_in, tmp)
        tmp.close()
        data = nib.load(tmp.name).get_fdata()
        os.remove(tmp.name)
        return data

# =========================
# COMPUTE HD95 PER FOLD
# =========================
def compute_hd95_from_summary(summary):
    hd_list = []

    for case in summary["metric_per_case"]:
        pred_path = case["prediction_file"]
        gt_path   = case["reference_file"]

        if not os.path.exists(pred_path) or not os.path.exists(gt_path):
            continue

        pred = load_nifti(pred_path)
        gt   = load_nifti(gt_path)

        pred = (pred > 0).astype(np.uint8)
        gt   = (gt > 0).astype(np.uint8)

        # skip empty masks (important!)
        if pred.sum() == 0 or gt.sum() == 0:
            continue

        try:
            hd = hd95(pred, gt)
            hd_list.append(hd)
        except:
            continue

    if len(hd_list) == 0:
        return np.nan

    return np.mean(hd_list)

# =========================
# EXTRACT OTHER METRICS
# =========================
def extract_metrics(summary):
    fm = summary["foreground_mean"]

    TP = fm["TP"]
    TN = fm["TN"]
    FP = fm["FP"]
    FN = fm["FN"]

    dice = fm["Dice"]
    iou  = fm["IoU"]

    sensitivity = TP / (TP + FN + 1e-8)
    specificity = TN / (TN + FP + 1e-8)
    precision   = TP / (TP + FP + 1e-8)

    # compute HD95 manually
    hd95_val = compute_hd95_from_summary(summary)

    return np.array([dice, iou, sensitivity, specificity, precision, hd95_val])

# =========================
# MAIN LOOP
# =========================
DATASET_NAME = config.HEAD_DATASET_NAME
BASE_RESULTS = os.path.join(config.NNUNET_RESULTS, DATASET_NAME)

FOLDS = [0, 1, 2, 3, 4]

all_metrics = []

for fold in FOLDS:
    summary_path = os.path.join(
        BASE_RESULTS,
        f"nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/fold_{fold}/validation/summary.json"
    )

    if not os.path.exists(summary_path):
        print(f"⚠️ Missing summary for fold {fold}")
        continue

    with open(summary_path, "r") as f:
        summary = json.load(f)

    metrics = extract_metrics(summary)
    all_metrics.append(metrics)

    print(f"\nFold {fold}:")
    print(f"Dice:        {metrics[0]:.4f}")
    print(f"IoU:         {metrics[1]:.4f}")
    print(f"Sensitivity: {metrics[2]:.4f}")
    print(f"Specificity: {metrics[3]:.4f}")
    print(f"Precision:   {metrics[4]:.4f}")
    print(f"HD95:        {metrics[5]:.4f}")

# =========================
# FINAL RESULTS
# =========================
all_metrics = np.array(all_metrics)

mean = np.nanmean(all_metrics, axis=0)
std  = np.nanstd(all_metrics, axis=0)

print("\n===== FINAL CROSS-VALIDATION RESULTS =====")
print(f"Dice:        {mean[0]:.4f} ± {std[0]:.4f}")
print(f"IoU:         {mean[1]:.4f} ± {std[1]:.4f}")
print(f"Sensitivity: {mean[2]:.4f} ± {std[2]:.4f}")
print(f"Specificity: {mean[3]:.4f} ± {std[3]:.4f}")
print(f"Precision:   {mean[4]:.4f} ± {std[4]:.4f}")
print(f"HD95:        {mean[5]:.4f} ± {std[5]:.4f}")