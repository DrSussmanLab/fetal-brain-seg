"""
combined_segmentation_evaluation.py
───────────────────────────────────

Unified evaluation script for:
  • Baseline deep learning models
      - unet
      - attention_unet
      - segresnet
      - dynunet
      - triattention

  • External segmentation tools
      - nnUNet
      - trinnUNet
      - fetal-bet
      - monaifbs

Features
────────
✓ Computes:
    - Dice (DSC)
    - IoU
    - Sensitivity
    - Specificity
    - Precision
    - Recall
    - F1
    - Volume Similarity
    - HD95

✓ Prints mean ± std table for every tool
✓ Performs paired t-tests: trinnUNet vs all other tools
✓ Logs metrics to MLflow
✓ Saves:
    - Per-case CSV
    - Summary CSV  (mean ± std per tool)
    - T-test CSV   (trinnUNet vs others)
    - Comparison bar plot
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import glob
import argparse
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import nibabel as nib
import mlflow

from scipy import stats
from scipy.ndimage import binary_erosion, zoom
from scipy.spatial import cKDTree

from tabulate import tabulate

try:
    import SimpleITK as sitk
 
    # ── Suppress the "unexpected scales in sform" ITK warning ──────────────
    # This is a cosmetic header issue written by MONAI's nibabel save; it does
    # not affect the image data that SimpleITK reads.
    sitk.ProcessObject.SetGlobalWarningDisplay(False)
 
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    warnings.warn("SimpleITK not installed — HD95 disabled.")
 
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════

CONFIG = {
    "baseline_json": config.BASELINE_JSON or None,
    "images_dir": os.path.join(config.NNUNET_RAW, config.HEAD_DATASET_NAME, "imagesTr"),
    "labels_dir": os.path.join(config.NNUNET_RAW, config.HEAD_DATASET_NAME, "labelsTr"),
    "baseline_root": config.BASELINE_ROOT,
    "baseline_models": [
        "unet",
        "attention_unet",
        "segresnet",
        "dynunet",
        "triattention",
    ],
    "tools": {
        "nnUNet": {
            "root": os.path.join(
                config.NNUNET_RESULTS,
                config.HEAD_DATASET_NAME,
                "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres",
            ),
            "num_folds": 5,
        },
        "trinnUNet": {
            "root": os.path.join(
                config.NNUNET_RESULTS,
                config.HEAD_DATASET_NAME,
                "MyCustomTrainer__nnUNetPlans__3d_fullres",
            ),
            "num_folds": 5,
        },
        "fetal-bet": {
            "pred_dir": config.FETAL_BET_PREDS_DIR,
            "pattern": "{case}_predicted_mask.nii.gz",
        },
        "monaifbs": {
            "pred_dir": config.MONAI_FBS_PREDS_DIR,
            "pattern": "{case}.nii.gz",
        },
        "fsl": {
            "root": config.SKULLSTRIP_RESULTS_DIR,
            "prefix": "fsl",
        },
        "hdbet": {
            "root": config.SKULLSTRIP_RESULTS_DIR,
            "prefix": "hdbet",
        },
    },
    "foreground_label": 1,
    "binarise_predictions": True,
}

METRIC_COLS = [
    "DSC", "IoU", "Sens", "Spec",
    "Precision", "Recall", "F1", "VolSim", "HD95",
]

mlflow.set_experiment("Combined_Fetal_Segmentation_Evaluation")


# ════════════════════════════════════════════════════════════════
# Metrics
# ════════════════════════════════════════════════════════════════

def dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    denom = pred.sum() + gt.sum()
    return (2 * inter / denom) if denom > 0 else 1.0


def iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return (inter / union) if union > 0 else 1.0


def sensitivity(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum()
    fn = (~pred & gt).sum()
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def specificity(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tn = (~pred & ~gt).sum()
    fp = (pred & ~gt).sum()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def precision(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum()
    fp = (pred & ~gt).sum()
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def recall(pred, gt):
    return sensitivity(pred, gt)


def f1_score(pred, gt):
    p = precision(pred, gt)
    r = recall(pred, gt)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def volume_similarity(pred, gt):
    vp = pred.astype(bool).sum()
    vg = gt.astype(bool).sum()
    denom = vp + vg
    return 1 - abs(vp - vg) / denom if denom > 0 else 1.0


def hausdorff95(pred, gt, spacing):
    if not HAS_SITK:
        return np.nan
    try:
        def surface(mask):
            return mask & ~binary_erosion(mask)

        ps = surface(pred.astype(bool))
        gs = surface(gt.astype(bool))

        if ps.sum() == 0 or gs.sum() == 0:
            return np.nan

        p_pts = np.column_stack(np.where(ps)) * np.array(spacing)
        g_pts = np.column_stack(np.where(gs)) * np.array(spacing)

        d1 = cKDTree(g_pts).query(p_pts)[0]
        d2 = cKDTree(p_pts).query(g_pts)[0]

        return np.percentile(np.concatenate([d1, d2]), 95)
    except Exception:
        return np.nan


def compute_metrics(pred, gt, spacing):
    return {
        "DSC":       dice(pred, gt),
        "IoU":       iou(pred, gt),
        "Sens":      sensitivity(pred, gt),
        "Spec":      specificity(pred, gt),
        "Precision": precision(pred, gt),
        "Recall":    recall(pred, gt),
        "F1":        f1_score(pred, gt),
        "VolSim":    volume_similarity(pred, gt),
        "HD95":      hausdorff95(pred, gt, spacing),
    }


# ════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════

def load_nifti_raw(path):
    """Return (data_int16, spacing, affine) without binarising."""
    img     = nib.load(path)
    data    = np.squeeze(np.asarray(img.dataobj)).astype(np.int16)
    spacing = img.header.get_zooms()[:3]
    return data, spacing, img.affine
 
 
import SimpleITK as sitk
import numpy as np

import SimpleITK as sitk
import numpy as np
def find_skullstrip_prediction(tool_name, case):
    """
    Finds outputs like:
      skullstrip_results/fsl_caseName_pred.nii.gz
      skullstrip_results/hdbet_caseName_pred.nii.gz
    """

    cfg = CONFIG["tools"][tool_name]
    root = cfg["root"]
    prefix = cfg["prefix"]

    # expected pattern
    pattern = f"{prefix}_{case}_pred.nii.gz"
    path = os.path.join(root, pattern)
    # print(path)

    if os.path.exists(path):
        return path

    return None
def align_to_reference(pred_path, gt_path):

    gt = sitk.ReadImage(gt_path)
    pred = sitk.ReadImage(pred_path)

    # enforce same orientation
    gt = sitk.DICOMOrient(gt, "RAS")
    pred = sitk.DICOMOrient(pred, "RAS")

    # resample prediction into GT grid
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(gt)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)

    pred_rs = resampler.Execute(pred)

    pred_arr = sitk.GetArrayFromImage(pred_rs)
    gt_arr   = sitk.GetArrayFromImage(gt)

    pred_bin = (pred_arr > 0).astype(np.uint8)
    gt_bin   = (gt_arr > 0).astype(np.uint8)

    spacing = gt.GetSpacing()  # 🔥 THIS is the correct one

    return pred_bin, gt_bin, spacing
 
# ════════════════════════════════════════════════════════════════
# Load baseline metrics from JSON
# ════════════════════════════════════════════════════════════════
import json
def load_baseline_results_from_json(json_path):

    with open(json_path, "r") as f:
        data = json.load(f)

    rows = []

    for model_name, folds in data.items():

        if model_name not in CONFIG["baseline_models"]:
            continue

        print("\n" + "=" * 70)
        print(f"Loading baseline JSON: {model_name}")
        print("=" * 70)

        for fold_name, fold_data in folds.items():

            fold_idx = int(fold_name.replace("fold_", ""))

            per_case = fold_data.get("per_case", {})

            for case_name, metrics in per_case.items():

                row = {
                    "Case": case_name,
                    "Tool": model_name,
                    "Fold": fold_idx,
                }

                for metric in METRIC_COLS:
                    row[metric] = metrics.get(metric, np.nan)

                rows.append(row)

                print(
                    f"  [OK] Fold {fold_idx} | "
                    f"{case_name} | "
                    f"DSC={metrics.get('DSC', np.nan):.4f}"
                )

    return rows 
# ── Drop-in replacement for evaluate_prediction in combined_segmentation_evaluation.py ──
 
def evaluate_prediction(tool_name, pred_path, gt_path):
    """
    Replaces the original evaluate_prediction which accepted an
    already-loaded gt array.  Now loads and aligns internally.
    """
    pred_bin, gt_bin, spacing = align_to_reference(pred_path, gt_path)
    return compute_metrics(pred_bin, gt_bin, spacing)


def collect_case_stems(images_dir):
    files = glob.glob(os.path.join(images_dir, "*.nii.gz"))
    stems = set()
    for f in files:
        stem = os.path.basename(f).replace(".nii.gz", "").replace("_0000", "")
        stems.add(stem)
    return sorted(stems)


def find_label(case):
    for ext in [".nii.gz", ".nii"]:
        p = os.path.join(CONFIG["labels_dir"], case + ext)
        if os.path.exists(p):
            return p
    return None


def resize_if_needed(pred, gt_shape):
    pred = np.squeeze(pred)
    while pred.ndim > 3:
        pred = np.squeeze(pred, axis=0)
    if pred.ndim != len(gt_shape):
        raise ValueError(f"Shape mismatch after squeeze: pred={pred.shape}, gt={gt_shape}")
    factors = [g / p for g, p in zip(gt_shape, pred.shape)]
    pred = zoom(pred.astype(float), factors, order=0)
    return (pred > 0.5).astype(np.uint8)


# ════════════════════════════════════════════════════════════════
# Prediction finders
# ════════════════════════════════════════════════════════════════
def find_baseline_prediction(model_name, case):
    root = config.BASELINE_ROOT
    case = case.replace(".nii.gz", "").replace(".nii", "")
    for fold in range(5):
        pred_dir = os.path.join(root, model_name, f"fold_{fold}", "validation_raw")
        pred_path = os.path.join(pred_dir, case + ".nii.gz")
        if os.path.exists(pred_path):
            return pred_path, fold
    return None, None


def find_nnunet_like_prediction(tool_name, case):
    cfg = CONFIG["tools"][tool_name]
    for fold in range(cfg["num_folds"]):
        pred_dir = os.path.join(cfg["root"], f"fold_{fold}", "validation")
        for ext in [".nii.gz", ".nii"]:
            p = os.path.join(pred_dir, case + ext)
            if os.path.exists(p):
                return p, fold
    return None, None


def find_tool_prediction(tool_name, case):
    cfg = CONFIG["tools"][tool_name]
    pattern = cfg["pattern"].replace("{case}", case)
    matches = glob.glob(os.path.join(cfg["pred_dir"], pattern))
    return matches[0] if matches else None


# ════════════════════════════════════════════════════════════════
# Single-prediction evaluator
# ════════════════════════════════════════════════════════════════




# ════════════════════════════════════════════════════════════════
# Summary printer
# ════════════════════════════════════════════════════════════════

def print_summary_table(df):
    """Print mean ± std for every tool across all metric columns."""

    tools = df["Tool"].unique()
    header = ["Tool"] + METRIC_COLS

    table_rows = []
    for tool in sorted(tools):
        sub = df[df["Tool"] == tool]
        row = [tool]
        for m in METRIC_COLS:
            vals = sub[m].dropna()
            if len(vals) == 0:
                row.append("—")
            else:
                row.append(f"{vals.mean():.4f} ± {vals.std():.4f}")
        table_rows.append(row)

    print("\n" + "=" * 110)
    print("MEAN ± STD PER TOOL")
    print("=" * 110)
    print(tabulate(table_rows, headers=header, tablefmt="fancy_grid"))


# ════════════════════════════════════════════════════════════════
# T-test: trinnUNet vs everything else
# ════════════════════════════════════════════════════════════════

def run_trinnunet_ttests(df):
    """
    Paired t-test between trinnUNet and every other tool,
    for every metric. Cases are matched by the order they
    appear (truncated to the shorter list).

    Returns a DataFrame of results and prints a table.
    """

    REFERENCE = "trinnUNet"

    if REFERENCE not in df["Tool"].values:
        print(f"\n[WARNING] '{REFERENCE}' not found in results — skipping t-tests.")
        return pd.DataFrame()

    other_tools = [t for t in df["Tool"].unique() if t != REFERENCE]

    ttest_rows = []

    print("\n" + "=" * 90)
    print(f"PAIRED T-TESTS  —  {REFERENCE}  vs  all other tools   (two-sided, α = 0.05)")
    print(f"  Positive t  →  {REFERENCE} > comparison tool")
    print("=" * 90)

    # ── higher-is-better metrics (for the ↑ direction indicator)
    HIGHER_IS_BETTER = {"DSC", "IoU", "Sens", "Spec", "Precision", "Recall", "F1", "VolSim"}

    for metric in METRIC_COLS:

        print(f"\n  [{metric}]")
        print(f"  {'Comparison tool':<20}  {'trinnUNet mean':>16}  "
              f"{'Other mean':>12}  {'t-stat':>8}  {'p-value':>9}  Sig")
        print(f"  {'-'*20}  {'-'*16}  {'-'*12}  {'-'*8}  {'-'*9}  ---")

        ref_vals = df[df["Tool"] == REFERENCE][metric].dropna().values

        for tool in other_tools:

            cmp_vals = df[df["Tool"] == tool][metric].dropna().values

            n = min(len(ref_vals), len(cmp_vals))

            if n < 2:
                print(f"  {tool:<20}  (insufficient data — n={n})")
                continue

            a = ref_vals[:n]
            b = cmp_vals[:n]

            t_stat, p_val = stats.ttest_rel(a, b, nan_policy="omit")

            mean_a = np.nanmean(a)
            mean_b = np.nanmean(b)

            # significance label
            if p_val < 0.001:
                sig = "***"
            elif p_val < 0.01:
                sig = "** "
            elif p_val < 0.05:
                better = (mean_a > mean_b) if metric in HIGHER_IS_BETTER else (mean_a < mean_b)
                sig = f"*  ({'↑trinn' if better else '↑' + tool[:5]})"
            else:
                sig = "ns "

            print(
                f"  {tool:<20}  {mean_a:>16.4f}  {mean_b:>12.4f}  "
                f"{t_stat:>+8.4f}  {p_val:>9.6f}  {sig}"
            )

            ttest_rows.append({
                "Metric":          metric,
                "Reference":       REFERENCE,
                "Comparison":      tool,
                "trinnUNet_mean":  mean_a,
                "Other_mean":      mean_b,
                "t_stat":          t_stat,
                "p_value":         p_val,
                "significant_0.05": p_val < 0.05,
            })

    return pd.DataFrame(ttest_rows)


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

def run(output_csv):

    cases = collect_case_stems(CONFIG["images_dir"])
    print(f"\nFound {len(cases)} cases\n")

    rows = []
    # ── Load baseline models from JSON ──────────────────────────

    baseline_rows = load_baseline_results_from_json(
        CONFIG["baseline_json"]
    )

    rows.extend(baseline_rows)

    # ── MLflow logging for baseline models ──────────────────────

    baseline_df = pd.DataFrame(baseline_rows)

    for model_name in baseline_df["Tool"].unique():

        with mlflow.start_run(run_name=model_name):

            sub = baseline_df[baseline_df["Tool"] == model_name]

            for metric_name in METRIC_COLS:

                vals = sub[metric_name].dropna().values

                if len(vals) == 0:
                    continue

                mlflow.log_metric(
                    f"mean_{metric_name}",
                    np.nanmean(vals)
                )

                mlflow.log_metric(
                    f"std_{metric_name}",
                    np.nanstd(vals)
                )

    # ── nnUNet & trinnUNet ───────────────────────────────────────
    for tool_name in ["nnUNet", "trinnUNet"]:

        print("\n" + "=" * 70)
        print(f"Evaluating: {tool_name}")
        print("=" * 70)

        for case in cases:

            label_path = find_label(case)
            if label_path is None:
                continue

            # gt, spacing = load_binary(label_path)

            pred_path, fold = find_nnunet_like_prediction(tool_name, case)
            if pred_path is None:
                continue

            metrics = evaluate_prediction(tool_name, pred_path, label_path)

            rows.append({"Case": case, "Tool": tool_name, "Fold": fold, **metrics})

            print(f"  [OK] Fold {fold} | {case} | DSC={metrics['DSC']:.4f}")

    # ── External tools ───────────────────────────────────────────
    for tool_name in ["fetal-bet", "monaifbs", "fsl", "hdbet"]:

        print("\n" + "=" * 70)
        print(f"Evaluating: {tool_name}")
        print("=" * 70)

        for case in cases:

            label_path = find_label(case)
            if label_path is None:
                continue

            # gt, spacing = load_binary(label_path)

            if tool_name in ["fsl", "hdbet"]:
                pred_path = find_skullstrip_prediction(tool_name, case)
            else:
                pred_path = find_tool_prediction(tool_name, case)
            if pred_path is None:
                continue

            metrics = evaluate_prediction(tool_name, pred_path, label_path)


            rows.append({"Case": case, "Tool": tool_name, "Fold": np.nan, **metrics})

            print(f"  [OK] {case} | DSC={metrics['DSC']:.4f}")

    # ── Build dataframe ─────────────────────────────────────────
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved per-case results → {output_csv}")

    # ── Mean ± std summary table ─────────────────────────────────
    print_summary_table(df)

    # Save summary CSV (one row per tool, columns: metric_mean / metric_std)
    summary_rows = []
    for tool in sorted(df["Tool"].unique()):
        sub = df[df["Tool"] == tool]
        row = {"Tool": tool}
        for m in METRIC_COLS:
            vals = sub[m].dropna()
            row[f"{m}_mean"] = np.nanmean(vals) if len(vals) else np.nan
            row[f"{m}_std"]  = np.nanstd(vals)  if len(vals) else np.nan
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_csv.replace(".csv", "_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved summary → {summary_csv}")

    # ── T-tests: trinnUNet vs all ────────────────────────────────
    ttest_df = run_trinnunet_ttests(df)

    if not ttest_df.empty:
        ttest_csv = output_csv.replace(".csv", "_ttests.csv")
        ttest_df.to_csv(ttest_csv, index=False)
        print(f"\nSaved t-tests → {ttest_csv}")

    # ── Bar chart ────────────────────────────────────────────────
    if HAS_MPL:

        means = df.groupby("Tool")[METRIC_COLS].mean()

        fig, ax = plt.subplots(figsize=(16, 7))

        x     = np.arange(len(METRIC_COLS))
        n     = len(means)
        width = 0.8 / n

        for i, tool in enumerate(means.index):
            vals = means.loc[tool].values
            ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=tool)

        ax.set_xticks(x)
        ax.set_xticklabels(METRIC_COLS, rotation=30, ha="right")
        ax.set_ylabel("Score")
        ax.set_title("Segmentation Comparison — Mean per Tool")
        ax.legend(loc="lower right")
        plt.tight_layout()

        plot_path = output_csv.replace(".csv", ".png")
        plt.savefig(plot_path, dpi=200)
        print(f"Saved plot → {plot_path}")


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="combined_segmentation_results.csv")
    args = parser.parse_args()

    run(args.output)