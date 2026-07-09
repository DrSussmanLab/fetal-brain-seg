import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import torch
import numpy as np
import mlflow

from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric, ConfusionMatrixMetric
from sklearn.model_selection import KFold

from preprocess import val_transforms
from models import get_model
from monai.transforms import SaveImage
import nibabel as nib
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mlflow.set_experiment("FetalHeadSegmentation_Evaluation")

# -----------------------------
# Load dataset
# -----------------------------
from scipy import stats
import matplotlib.pyplot as plt

def cohens_d(x, y):

    diff = np.array(x) - np.array(y)

    return diff.mean() / (diff.std(ddof=1) + 1e-12)


def mean_ci95(values):

    n = len(values)

    mean = np.mean(values)

    se = stats.sem(values)

    h = se * stats.t.ppf(0.975, df=n - 1)

    return mean, mean - h, mean + h


def bland_altman_plot(
    method_a,
    method_b,
    label_a,
    label_b,
    metric_name,
    save_path,
):

    means = (np.array(method_a) + np.array(method_b)) / 2
    diffs = np.array(method_a) - np.array(method_b)

    md = diffs.mean()
    sd = diffs.std(ddof=1)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.scatter(means, diffs)

    ax.axhline(
        md,
        linestyle="-",
        label=f"Mean diff = {md:.3f}"
    )

    ax.axhline(
        md + 1.96 * sd,
        linestyle="--",
        label=f"+1.96 SD = {md + 1.96 * sd:.3f}"
    )

    ax.axhline(
        md - 1.96 * sd,
        linestyle="--",
        label=f"-1.96 SD = {md - 1.96 * sd:.3f}"
    )

    ax.set_xlabel(f"Mean of {label_a} & {label_b}")
    ax.set_ylabel(f"Difference ({label_a} − {label_b})")
    ax.set_title(f"Bland-Altman: {metric_name}")

    ax.legend(fontsize=8)

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.savefig(save_path, dpi=150)

    plt.close()
def load_files(data_path):

    samples = os.listdir(data_path)

    image_files = [os.path.join(data_path, s, f"{s}.images.nii") for s in samples]
    label_files = [os.path.join(data_path, s, f"{s}.labels_head.nii") for s in samples]

    image_files.sort()
    label_files.sort()

    return image_files, label_files


data_path = config.HEAD_SEG_DATA_PATH

image_paths, label_paths = load_files(data_path)

data_dicts = [
    {"image": img, "label": lbl}
    for img, lbl in zip(image_paths, label_paths)
]

# -----------------------------
# Metrics
# -----------------------------

dice_metric = DiceMetric(include_background=True, reduction="mean")

hd95_metric = HausdorffDistanceMetric(
    include_background=True,
    percentile=95
)

conf_metric = ConfusionMatrixMetric(
    metric_name=["sensitivity", "specificity", "precision"],
    include_background=True,
    reduction="mean"
)
def compute_iou(pred, target):

    pred = pred.bool()
    target = target.bool()

    intersection = (pred & target).sum().float()
    union = (pred | target).sum().float()

    if union == 0:
        return torch.tensor(1.0)

    return intersection / union

def volume_difference(pred, target):

    pred_vol = pred.sum().float()
    gt_vol = target.sum().float()

    if gt_vol == 0:
        return torch.tensor(0.0)

    return torch.abs(pred_vol - gt_vol) / gt_vol * 100
# -----------------------------
# KFold split
# -----------------------------

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

MODELS = ['unet', 'attention_unet', 'segresnet', 'dynunet', 'triattention']
# MODELS = ['triattention']
all_fold_results = {}   # all_fold_results[model][metric] = np.array(n_folds,)
for model_name in MODELS:

    with mlflow.start_run(run_name=f"{model_name}_evaluation"):

        fold_dice = []
        fold_hd95 = []
        fold_sens = []
        fold_spec = []
        fold_prec = []
        fold_iou = []
        fold_vol_diff = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(data_dicts)):

            print(f"Evaluating {model_name} Fold {fold+1}")

            val_files = [data_dicts[i] for i in val_idx]

            val_dataset = CacheDataset(
                data=val_files,
                transform=val_transforms,
                cache_rate=0.2
            )

            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
            save_dir = f"./predictions/{model_name}/fold_{fold+1}"
            os.makedirs(save_dir, exist_ok=True)



            model = get_model(model_name).to(device)

            model_path = f"{model_name}_best_fold{fold}.pth"
            print(f"Loading: {model_path}")

            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()

            dice_metric.reset()
            hd95_metric.reset()
            conf_metric.reset()
            iou_scores = []
            vol_diffs = []
            save_dir = f"saved_masks/{model_name}/fold_{fold+1}"
            os.makedirs(save_dir, exist_ok=True)

            with torch.no_grad():

                for batch in val_loader:

                    x = batch["image"].to(device)
                    y = batch["label"].to(device)

                    pred = sliding_window_inference(
                        inputs=x,
                        roi_size=(256,256,64),
                        sw_batch_size=1,
                        predictor=model,
                        overlap=0.5
                    )
                    if isinstance(pred, tuple):
                        pred = pred[0]
                    # pred = torch.sigmoid(pred)
            
                    pred_bin = (pred > 0.5).float()
                    pred_mask = pred_bin[0, 0]  # shape (256, 256, 64)
                    pred_mask_T = pred_mask.permute(0, 2, 1)
                    img_orig_path = batch["image"].meta["filename_or_obj"][0]
                    img_orig_nii = nib.load(img_orig_path)  # e.g., f"{s}.images.nii"
                    img_orig_np = img_orig_nii.get_fdata()
                    target_shape = img_orig_np.shape  # usually (H_orig, W_orig, D_orig)
                    affine = img_orig_nii.affine
                    filename = os.path.basename(img_orig_path).replace(".images.nii", "")

                    import torch.nn.functional as F

                    # pred_mask_T is (256, 64, 256) → we want to resample to (H_orig, W_orig, D_orig)
                    # add batch and channel dims
                    pred_T = pred_mask_T.unsqueeze(0).unsqueeze(0)  # (1, 1, 256, 64, 256)

                    # interpolate to original shape
                    pred_up = F.interpolate(
                        pred_T,
                        size=target_shape,        # (H_orig, W_orig, D_orig)
                        mode="nearest",           # since mask is 0/1
                    )

                    pred_up_np = pred_up[0, 0].cpu().numpy()
                    nib.save(
                    nib.Nifti1Image(pred_up_np, affine),
                    os.path.join(save_dir, f"{filename}_pred_orig.nii.gz")
                        )
                   

                    dice_metric(y_pred=pred_bin, y=y)
                    hd95_metric(y_pred=pred_bin, y=y)
                    conf_metric(y_pred=pred_bin, y=y)

                    iou = compute_iou(pred_bin, y)
                    vol_diff = volume_difference(pred_bin, y)

                    iou_scores.append(iou.item())
                    vol_diffs.append(vol_diff.item())
                    

            dice = dice_metric.aggregate().item()
            hd95 = hd95_metric.aggregate().item()

            sens, spec, prec = conf_metric.aggregate()

            mean_iou = np.mean(iou_scores)
            mean_vol_diff = np.mean(vol_diffs)

            fold_iou.append(mean_iou)
            fold_vol_diff.append(mean_vol_diff)

            dice_metric.reset()
            hd95_metric.reset()
            conf_metric.reset()

            print("Dice:", dice)
            print("HD95:", hd95)

            fold_dice.append(dice)
            fold_hd95.append(hd95)
            fold_sens.append(sens.item())
            fold_spec.append(spec.item())
            fold_prec.append(prec.item())
            # After collecting fold_dice, fold_hd95, etc., store all metrics
            all_fold_results[model_name] = {
                "dice":      np.array(fold_dice),
                "hd95":      np.array(fold_hd95),
                "sens":      np.array(fold_sens),
                "spec":      np.array(fold_spec),
                "prec":      np.array(fold_prec),
                "iou":       np.array(fold_iou),
                "vol_diff":  np.array(fold_vol_diff),
            }
            print(all_fold_results)

        # -----------------------------
        # Log to MLflow
        # -----------------------------

        mlflow.log_metric("mean_dice", np.mean(fold_dice))
        mlflow.log_metric("std_dice", np.std(fold_dice))

        mlflow.log_metric("mean_hd95", np.mean(fold_hd95))
        mlflow.log_metric("std_hd95", np.std(fold_hd95))

        mlflow.log_metric("mean_sensitivity", np.mean(fold_sens))
        mlflow.log_metric("std_sensitivity", np.std(fold_sens))

        mlflow.log_metric("mean_specificity", np.mean(fold_spec))
        mlflow.log_metric("std_specificity", np.std(fold_spec))

        mlflow.log_metric("mean_precision", np.mean(fold_prec))
        mlflow.log_metric("std_precision", np.std(fold_prec))

        mlflow.log_metric("mean_iou", np.mean(fold_iou))
        mlflow.log_metric("std_iou", np.std(fold_iou))

        mlflow.log_metric("mean_volume_diff", np.mean(fold_vol_diff))
        mlflow.log_metric("std_volume_diff", np.std(fold_vol_diff))

        print("\n==============================")
        print("Model:", model_name)
        print('Fold Dice', fold_dice)
        print('Fold HD95', fold_hd95)
        print('Fold sensitivity', fold_sens)
        print('Fold specifici', fold_spec)
        print('Fold precision', fold_prec)
        print('Fold iou', fold_iou)
        print('Fold volume diff ', fold_vol_diff)

        print(f"Dice:        {np.mean(fold_dice):.4f} ± {np.std(fold_dice):.4f}")
        print(f"IoU:         {np.mean(fold_iou):.4f} ± {np.std(fold_iou):.4f}")
        print(f"Sensitivity: {np.mean(fold_sens):.4f} ± {np.std(fold_sens):.4f}")
        print(f"Specificity: {np.mean(fold_spec):.4f} ± {np.std(fold_spec):.4f}")
        print(f"Precision:   {np.mean(fold_prec):.4f} ± {np.std(fold_prec):.4f}")
        print(f"HD95:        {np.mean(fold_hd95):.4f} ± {np.std(fold_hd95):.4f}")
        print(f"Vol Diff %:  {np.mean(fold_vol_diff):.2f} ± {np.std(fold_vol_diff):.2f}")

        print("==============================\n")


# =========================================================
# Statistical Analysis
# =========================================================

REF_MODEL = "triattention"

OTHER_MODELS = [m for m in MODELS if m != REF_MODEL]

METRICS = ["dice", "hd95", "sens", "spec", "prec", "iou", "vol_diff"]

METRIC_LABELS = {
    "dice":     "Dice",
    "hd95":     "HD95",
    "sens":     "Sensitivity",
    "spec":     "Specificity",
    "prec":     "Precision",
    "iou":      "IoU",
    "vol_diff": "Volume Diff %",
}

alpha = 0.05
n_comparisons = len(OTHER_MODELS)
alpha_bonf = alpha / n_comparisons

print(f"\nBonferroni-adjusted alpha = {alpha_bonf:.4f}")

os.makedirs("bland_altman", exist_ok=True)

with mlflow.start_run(run_name="statistical_analysis"):

    for metric in METRICS:

        print(f"\n{'='*70}")
        print(f"Metric: {METRIC_LABELS[metric]}")
        print(f"{'='*70}")

        ref_vals = all_fold_results[REF_MODEL][metric]

        # -------------------------------------------------
        # Reference model normality
        # -------------------------------------------------

        sw_stat, sw_p = stats.shapiro(ref_vals)

        print(
            f"\nShapiro-Wilk ({REF_MODEL}): "
            f"W={sw_stat:.4f}  p={sw_p:.4f}  "
            f"{'NORMAL' if sw_p > 0.05 else 'NON-NORMAL'}"
        )

        for m in OTHER_MODELS:

            if m not in all_fold_results:
                continue

            x = all_fold_results[m][metric]
            y = ref_vals

            # -------------------------------------------------
            # Normality test
            # -------------------------------------------------

            sw_m_stat, sw_m_p = stats.shapiro(x)

            # -------------------------------------------------
            # Paired t-test
            # -------------------------------------------------

            t_stat, p_val = stats.ttest_rel(x, y, nan_policy="omit")

            # -------------------------------------------------
            # Confidence interval
            # -------------------------------------------------

            diffs = y - x

            ci_lo, ci_hi = stats.t.interval(
                0.95,
                df=len(diffs) - 1,
                loc=np.mean(diffs),
                scale=stats.sem(diffs),
            )

            # -------------------------------------------------
            # Effect size
            # -------------------------------------------------

            d = cohens_d(y, x)

            sig_p05 = "YES" if p_val < 0.05 else "NO"
            sig_bonf = "YES" if p_val < alpha_bonf else "NO"

            print(f"\n{REF_MODEL} vs {m}")

            print(
                f"Shapiro-Wilk ({m}): "
                f"W={sw_m_stat:.4f}  p={sw_m_p:.4f}  "
                f"{'NORMAL' if sw_m_p > 0.05 else 'NON-NORMAL'}"
            )

            print(
                f"Paired t-test: "
                f"t={t_stat:.4f}  p={p_val:.4f}"
            )

            print(
                f"95% CI Difference: "
                f"[{ci_lo:.4f}, {ci_hi:.4f}]"
            )

            print(f"Cohen's d: {d:.4f}")

            print(f"Significant (0.05): {sig_p05}")

            print(
                f"Significant (Bonferroni={alpha_bonf:.4f}): "
                f"{sig_bonf}"
            )

            # -------------------------------------------------
            # Bland-Altman plot
            # -------------------------------------------------

            ba_path = os.path.join(
                "bland_altman",
                f"{metric}_{REF_MODEL}_vs_{m}.png"
            )

            bland_altman_plot(
                y,
                x,
                REF_MODEL,
                m,
                METRIC_LABELS[metric],
                ba_path,
            )

            print(f"Bland-Altman saved: {ba_path}")

            # -------------------------------------------------
            # MLflow logging
            # -------------------------------------------------

            prefix = f"{metric}_{m}_vs_{REF_MODEL}"

            mlflow.log_metric(f"tstat_{prefix}", t_stat)
            mlflow.log_metric(f"pval_{prefix}", p_val)

            mlflow.log_metric(f"ci_lo_{prefix}", ci_lo)
            mlflow.log_metric(f"ci_hi_{prefix}", ci_hi)

            mlflow.log_metric(f"cohens_d_{prefix}", d)

            mlflow.log_metric(f"shapiro_p_{prefix}", sw_m_p)

            mlflow.log_artifact(ba_path)