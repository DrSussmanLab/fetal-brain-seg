"""
ablation_study.py
=================
Ablation training + evaluation in one script.
Uses the nnU-Net 5-fold cross-validation splits (loaded from splits_final.json).
Each ablation variant is trained and evaluated across all folds,
with mask files saved and full stats (Dice, HD95, IoU, Vol Diff, CIs,
effect sizes, Bland-Altman, normality tests) computed at the end.
"""

import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch

from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric, ConfusionMatrixMetric
from scipy import stats
from math import sqrt

from preprocess import train_transforms, val_transforms
from metrics import deep_supervision_loss, segmentation_loss
from models import get_model   # your existing model factory

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────

DATA_PATH = config.HEAD_SEG_DATA_PATH
NNUNET_SPLITS = os.path.join(
    config.NNUNET_PREPROCESSED, config.HEAD_DATASET_NAME, "splits_final.json"
)
SAVE_ROOT       = "./ablation_outputs"
NUM_EPOCHS      = 100
LR              = 1e-4
PATIENCE        = 15
ROI_SIZE        = (256, 256, 64)
FULL_MODEL_NAME = "full_triattention"   # reference model in statistical tests

# Ablation configurations ─ each entry is a dict of flags passed to get_ablation_model()
# Add/remove entries here to extend the study.
ABLATION_CONFIGS = [
    {"name": "baseline_nnunet",   "use_eca": False, "use_aspp": False, "use_attention_gate": False, "use_se": False, "deep_supervision": False},
    {"name": "eca_only",          "use_eca": True,  "use_aspp": False, "use_attention_gate": False, "use_se": False, "deep_supervision": False},
    {"name": "aspp_only",         "use_eca": False, "use_aspp": True,  "use_attention_gate": False, "use_se": False, "deep_supervision": False},
    {"name": "attention_gate",    "use_eca": False, "use_aspp": False, "use_attention_gate": True,  "use_se": False, "deep_supervision": False},
    {"name": "se_only",           "use_eca": False, "use_aspp": False, "use_attention_gate": False, "use_se": True,  "deep_supervision": False},
    {"name": "full_triattention", "use_eca": True,  "use_aspp": True,  "use_attention_gate": True,  "use_se": True,  "deep_supervision": True },
]

METRICS_KEYS = ["dice", "hd95", "sens", "spec", "prec", "iou", "vol_diff"]
METRIC_LABELS = {
    "dice":     "Dice",
    "hd95":     "HD95 (mm)",
    "sens":     "Sensitivity",
    "spec":     "Specificity",
    "prec":     "Precision",
    "iou":      "IoU",
    "vol_diff": "Volume Diff %",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mlflow.set_experiment("FetalMRI_AblationStudy")

# ──────────────────────────────────────────────────────────────
# HELPERS: data loading
# ──────────────────────────────────────────────────────────────

def load_files(data_path):
    samples = sorted(os.listdir(data_path))
    image_files = [os.path.join(data_path, s, f"{s}.images.nii") for s in samples]
    label_files = [os.path.join(data_path, s, f"{s}.labels_head.nii") for s in samples]
    return image_files, label_files


def load_nnunet_splits(splits_path, data_dicts):
    """
    Load nnU-Net splits_final.json.
    Each entry has keys 'train' and 'val' containing case identifiers (strings).
    Maps case IDs back to indices in data_dicts using the image filename.
    Returns list of (train_indices, val_indices) tuples, one per fold.
    """
    with open(splits_path) as f:
        splits = json.load(f)

    # Build lookup: case_id → index in data_dicts
    id_to_idx = {}
    for i, d in enumerate(data_dicts):
        case_id = os.path.basename(os.path.dirname(d["image"]))
        id_to_idx[case_id] = i

    fold_splits = []
    for fold_dict in splits:
        train_ids = fold_dict["train"]
        val_ids   = fold_dict["val"]
        train_idx = [id_to_idx[c] for c in train_ids if c in id_to_idx]
        val_idx   = [id_to_idx[c] for c in val_ids   if c in id_to_idx]
        fold_splits.append((train_idx, val_idx))

    return fold_splits


# ──────────────────────────────────────────────────────────────
# HELPERS: model factory for ablation
# ──────────────────────────────────────────────────────────────

def get_ablation_model(config: dict):
    """
    Instantiate a model variant according to the ablation config flags.
    Replace the body of this function with your actual model constructors.
    The pattern below assumes your triattention/nnunet model accepts keyword flags.
    """
    name = config["name"]

    if name == "baseline_nnunet":
        # Vanilla nnU-Net (or your plain UNet baseline)
        return get_model("unet")

    # For all other variants, build your Tri-Attention nnU-Net with
    # components toggled on/off via constructor args.
    # Adjust the import and class name to match your actual code:
    from triatt import AttentionUNetDeepSupervision
    model = AttentionUNetDeepSupervision(
        use_eca            = config.get("use_eca",            False),
        use_aspp           = config.get("use_aspp",           False),
        use_attention_gate = config.get("use_attention_gate", False),
        use_se             = config.get("use_se",             False),
        deep_supervision   = config.get("deep_supervision",   False),
    )
    return model


# ──────────────────────────────────────────────────────────────
# HELPERS: deep supervision labels
# ──────────────────────────────────────────────────────────────

def create_multiscale_labels(label):
    label128 = F.interpolate(label, size=(128, 128, 32), mode="nearest")
    label64  = F.interpolate(label, size=(64, 64, 16),   mode="nearest")
    label32  = F.interpolate(label, size=(32, 32, 8),    mode="nearest")
    return label, label128, label64, label32


# ──────────────────────────────────────────────────────────────
# HELPERS: evaluation metrics
# ──────────────────────────────────────────────────────────────

dice_metric  = DiceMetric(include_background=True, reduction="mean")
hd95_metric  = HausdorffDistanceMetric(include_background=True, percentile=95)
conf_metric  = ConfusionMatrixMetric(
    metric_name=["sensitivity", "specificity", "precision"],
    include_background=True, reduction="mean"
)


def compute_iou(pred, target):
    pred   = pred.bool()
    target = target.bool()
    inter  = (pred & target).sum().float()
    union  = (pred | target).sum().float()
    return (inter / union) if union > 0 else torch.tensor(1.0)


def volume_difference(pred, target):
    pred_vol = pred.sum().float()
    gt_vol   = target.sum().float()
    if gt_vol == 0:
        return torch.tensor(0.0)
    return torch.abs(pred_vol - gt_vol) / gt_vol * 100


def log_grid(image, label, pred, epoch, sample_id, run_name):
    img = image[0, 0].detach().cpu().numpy()
    lbl = label[0, 0].detach().cpu().numpy()
    prd = (pred[0, 0].detach().cpu().numpy() > 0.5).astype(np.float32)

    z_slices = [img.shape[2] // 4, img.shape[2] // 2, 3 * img.shape[2] // 4]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))

    for col, z in enumerate(z_slices):
        axes[0, col].imshow(img[:, :, z], cmap="gray"); axes[0, col].axis("off")
        axes[1, col].imshow(img[:, :, z], cmap="gray")
        axes[1, col].imshow(lbl[:, :, z], cmap="jet", alpha=0.4); axes[1, col].axis("off")
        axes[2, col].imshow(img[:, :, z], cmap="gray")
        axes[2, col].imshow(prd[:, :, z], cmap="jet", alpha=0.4); axes[2, col].axis("off")

    axes[0, 0].set_ylabel("MRI", fontsize=12)
    axes[1, 0].set_ylabel("Ground Truth", fontsize=12)
    axes[2, 0].set_ylabel("Prediction", fontsize=12)
    plt.tight_layout()
    mlflow.log_figure(fig, f"val_grids/{run_name}/epoch{epoch}_s{sample_id}.png")
    plt.close()


def save_pred_mask(pred_bin, batch, save_dir, filename_stem):
    """Resample binary prediction back to original image space and save as .nii.gz"""
    pred_mask   = pred_bin[0, 0]                          # (H, W, D) in patch space
    pred_mask_T = pred_mask.permute(0, 2, 1)              # match nibabel axis order

    img_path    = batch["image"].meta["filename_or_obj"][0]
    img_nii     = nib.load(img_path)
    target_shape = img_nii.get_fdata().shape
    affine       = img_nii.affine

    pred_up = F.interpolate(
        pred_mask_T.unsqueeze(0).unsqueeze(0).float(),
        size=target_shape,
        mode="nearest"
    )
    pred_np = pred_up[0, 0].cpu().numpy()
    os.makedirs(save_dir, exist_ok=True)
    nib.save(
        nib.Nifti1Image(pred_np, affine),
        os.path.join(save_dir, f"{filename_stem}_pred.nii.gz")
    )


# ──────────────────────────────────────────────────────────────
# HELPERS: statistics
# ──────────────────────────────────────────────────────────────

def cohens_d(x, y):
    """Paired Cohen's d effect size."""
    diff = np.array(x) - np.array(y)
    return diff.mean() / (diff.std(ddof=1) + 1e-12)


def mean_ci95(values):
    """95% CI for the mean of fold-level scores."""
    n  = len(values)
    m  = np.mean(values)
    se = stats.sem(values)
    h  = se * stats.t.ppf(0.975, df=n - 1)
    return m, m - h, m + h


def bland_altman_plot(method_a, method_b, label_a, label_b, metric_name, save_path):
    """Save a Bland-Altman plot comparing two arrays of fold-level means."""
    means = (np.array(method_a) + np.array(method_b)) / 2
    diffs = np.array(method_a) - np.array(method_b)
    md    = diffs.mean()
    sd    = diffs.std(ddof=1)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(means, diffs, color="steelblue", zorder=3)
    ax.axhline(md,        color="black",  linestyle="-",  label=f"Mean diff = {md:.3f}")
    ax.axhline(md + 1.96 * sd, color="red", linestyle="--", label=f"+1.96 SD = {md+1.96*sd:.3f}")
    ax.axhline(md - 1.96 * sd, color="red", linestyle="--", label=f"-1.96 SD = {md-1.96*sd:.3f}")
    ax.set_xlabel(f"Mean of {label_a} & {label_b}")
    ax.set_ylabel(f"Difference ({label_a} − {label_b})")
    ax.set_title(f"Bland-Altman: {metric_name}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


def run_statistics(all_results, ref_name, save_dir):
    """
    For every ablation variant vs the reference model:
      - Shapiro-Wilk normality test
      - Paired t-test + Bonferroni correction
      - 95% CI on the difference
      - Cohen's d effect size
      - Bland-Altman plot
    Prints and returns a results dict.
    """
    other_names = [n for n in all_results if n != ref_name]
    n_comp      = max(len(other_names), 1)
    alpha_bonf  = 0.05 / n_comp

    stat_rows = []

    for metric in METRICS_KEYS:
        ref_vals = all_results[ref_name][metric]

        print(f"\n{'='*70}")
        print(f"Metric: {METRIC_LABELS[metric]}")
        print(f"{'='*70}")

        # Normality of reference
        sw_stat, sw_p = stats.shapiro(ref_vals)
        print(f"  Shapiro-Wilk ({ref_name}): W={sw_stat:.4f}  p={sw_p:.4f}  "
              f"{'NORMAL' if sw_p>0.05 else 'NON-NORMAL'}")

        for variant in other_names:
            var_vals = all_results[variant][metric]

            # Normality of variant
            sw_v_stat, sw_v_p = stats.shapiro(var_vals)

            # Paired t-test
            t_stat, p_val = stats.ttest_rel(ref_vals, var_vals, nan_policy="omit")

            # 95% CI on the difference
            diffs = ref_vals - var_vals
            n     = len(diffs)
            ci_lo, ci_hi = stats.t.interval(0.95, df=n-1,
                                             loc=diffs.mean(),
                                             scale=stats.sem(diffs))

            # Effect size
            d = cohens_d(ref_vals, var_vals)

            sig_raw  = p_val < 0.05
            sig_bonf = p_val < alpha_bonf

            print(f"\n  {ref_name} vs {variant}")
            print(f"    Shapiro-Wilk ({variant}): W={sw_v_stat:.4f}  p={sw_v_p:.4f}  "
                  f"{'NORMAL' if sw_v_p>0.05 else 'NON-NORMAL'}")
            print(f"    Paired t: t={t_stat:.4f}  p={p_val:.4f}  "
                  f"sig(0.05)={'YES' if sig_raw else 'NO'}  "
                  f"sig(Bonf={alpha_bonf:.4f})={'YES' if sig_bonf else 'NO'}")
            print(f"    95% CI on diff: [{ci_lo:.4f}, {ci_hi:.4f}]")
            print(f"    Cohen's d: {d:.4f}")

            # Bland-Altman plot
            ba_path = os.path.join(save_dir, "bland_altman",
                                   f"{metric}_{ref_name}_vs_{variant}.png")
            bland_altman_plot(ref_vals, var_vals,
                              ref_name, variant,
                              METRIC_LABELS[metric], ba_path)
            mlflow.log_artifact(ba_path, artifact_path="bland_altman")

            stat_rows.append({
                "metric":    metric,
                "ref":       ref_name,
                "variant":   variant,
                "t_stat":    t_stat,
                "p_val":     p_val,
                "sig_raw":   sig_raw,
                "sig_bonf":  sig_bonf,
                "ci_lo":     ci_lo,
                "ci_hi":     ci_hi,
                "cohens_d":  d,
            })

    return stat_rows


# ──────────────────────────────────────────────────────────────
# CORE: train one variant for one fold
# ──────────────────────────────────────────────────────────────

def train_fold(config, fold, train_files, val_files, run_name):
    model = get_ablation_model(config).to(device)
    uses_ds = config.get("deep_supervision", False)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    patience_ctr = 0
    best_dice    = 0.0

    train_dataset = CacheDataset(data=train_files, transform=train_transforms, cache_rate=0.2)
    val_dataset   = CacheDataset(data=val_files,   transform=val_transforms,   cache_rate=0.2)
    train_loader  = DataLoader(train_dataset, batch_size=1, shuffle=True,  num_workers=0)
    val_loader    = DataLoader(val_dataset,   batch_size=1, shuffle=False, num_workers=0)

    val_dice_metric = DiceMetric(include_background=True, reduction="mean")

    def predictor(x):
        out = model(x)
        return out[0] if isinstance(out, tuple) else out

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            optimizer.zero_grad()

            out = model(x)

            if uses_ds and isinstance(out, tuple):
                y_full, y128, y64, y32 = create_multiscale_labels(y)
                loss = deep_supervision_loss(out, (y_full, y128, y64, y32))
            else:
                p = out[0] if isinstance(out, tuple) else out
                loss = segmentation_loss(p, y)

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)
        mlflow.log_metric("train_loss", epoch_loss, step=epoch)

        # ── validation ──
        model.eval()
        val_dice_metric.reset()

        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                x = batch["image"].to(device)
                y = batch["label"].to(device)
                pred = sliding_window_inference(x, ROI_SIZE, 1, predictor, overlap=0.5)
                pred_bin = (pred > 0.5).float()
                val_dice_metric(y_pred=pred_bin, y=y)

                if i == 0 and epoch % 5 == 0:
                    log_grid(x, y, pred, epoch, i, run_name)

        dice = val_dice_metric.aggregate().item()
        mlflow.log_metric("val_dice", dice, step=epoch)

        if dice > best_dice:
            best_dice    = dice
            patience_ctr = 0
            ckpt_path = os.path.join(SAVE_ROOT, "checkpoints",
                                     f"{config['name']}_fold{fold}.pth")
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            mlflow.pytorch.log_model(model, f"model_fold{fold}")
        else:
            patience_ctr += 1

        if patience_ctr >= PATIENCE:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    print(f"  Best val Dice fold {fold+1}: {best_dice:.4f}")
    mlflow.log_metric("best_val_dice", best_dice)
    return best_dice


# ──────────────────────────────────────────────────────────────
# CORE: evaluate one variant for one fold
# ──────────────────────────────────────────────────────────────

def evaluate_fold(config, fold, val_files):
    model = get_ablation_model(config).to(device)
    ckpt_path = os.path.join(SAVE_ROOT, "checkpoints",
                             f"{config['name']}_fold{fold}.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    def predictor(x):
        out = model(x)
        return out[0] if isinstance(out, tuple) else out

    val_dataset = CacheDataset(data=val_files, transform=val_transforms, cache_rate=0.2)
    val_loader  = DataLoader(val_dataset, batch_size=1, shuffle=False)

    dice_metric.reset()
    hd95_metric.reset()
    conf_metric.reset()
    iou_list = []
    vd_list  = []

    save_dir = os.path.join(SAVE_ROOT, "masks", config["name"], f"fold_{fold+1}")

    with torch.no_grad():
        for batch in val_loader:
            x = batch["image"].to(device)
            y = batch["label"].to(device)

            pred     = sliding_window_inference(x, ROI_SIZE, 1, predictor, overlap=0.5)
            pred_bin = (pred > 0.5).float()

            # save mask
            img_path = batch["image"].meta["filename_or_obj"][0]
            stem     = os.path.basename(img_path).replace(".images.nii", "")
            save_pred_mask(pred_bin, batch, save_dir, stem)

            dice_metric(y_pred=pred_bin, y=y)
            hd95_metric(y_pred=pred_bin, y=y)
            conf_metric(y_pred=pred_bin, y=y)
            iou_list.append(compute_iou(pred_bin, y).item())
            vd_list.append(volume_difference(pred_bin, y).item())

    dice              = dice_metric.aggregate().item()
    hd95              = hd95_metric.aggregate().item()
    sens, spec, prec  = conf_metric.aggregate()

    return {
        "dice":     dice,
        "hd95":     hd95,
        "sens":     sens.item(),
        "spec":     spec.item(),
        "prec":     prec.item(),
        "iou":      np.mean(iou_list),
        "vol_diff": np.mean(vd_list),
    }


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────

def main():
    # ── load data ──
    image_paths, label_paths = load_files(DATA_PATH)
    data_dicts = [{"image": img, "label": lbl}
                  for img, lbl in zip(image_paths, label_paths)]

    # ── load nnU-Net splits ──
    fold_splits = load_nnunet_splits(NNUNET_SPLITS, data_dicts)
    print(f"Loaded {len(fold_splits)} folds from nnU-Net splits.")

    all_results = {}   # all_results[variant_name][metric] = np.array(n_folds,)

    # ── train + evaluate each ablation variant ──
    for config in ABLATION_CONFIGS:
        variant_name = config["name"]
        print(f"\n{'#'*60}")
        print(f"  VARIANT: {variant_name}")
        print(f"{'#'*60}")

        fold_metrics = {k: [] for k in METRICS_KEYS}

        with mlflow.start_run(run_name=variant_name):
            mlflow.log_params({k: v for k, v in config.items() if k != "name"})

            for fold, (train_idx, val_idx) in enumerate(fold_splits):
                train_files = [data_dicts[i] for i in train_idx]
                val_files   = [data_dicts[i] for i in val_idx]

                run_name = f"{variant_name}_fold{fold+1}"
                print(f"\n  --- Fold {fold+1}/{len(fold_splits)} ---")

                with mlflow.start_run(run_name=run_name, nested=True):
                    mlflow.log_params({
                        "fold":       fold + 1,
                        "n_train":    len(train_files),
                        "n_val":      len(val_files),
                        "epochs":     NUM_EPOCHS,
                        "lr":         LR,
                        "patience":   PATIENCE,
                        "roi_size":   str(ROI_SIZE),
                        "variant":    variant_name,
                    })

                    # train
                    train_fold(config, fold, train_files, val_files, run_name)

                    # evaluate
                    fold_res = evaluate_fold(config, fold, val_files)

                    for k, v in fold_res.items():
                        fold_metrics[k].append(v)
                        mlflow.log_metric(k, v)

                    # per-fold summary
                    print(f"    Dice={fold_res['dice']:.4f}  "
                          f"HD95={fold_res['hd95']:.2f}  "
                          f"IoU={fold_res['iou']:.4f}  "
                          f"VolDiff={fold_res['vol_diff']:.2f}%")

            # ── aggregate across folds ──
            for k in METRICS_KEYS:
                arr  = np.array(fold_metrics[k])
                m, lo, hi = mean_ci95(arr)
                mlflow.log_metric(f"mean_{k}",    m)
                mlflow.log_metric(f"std_{k}",     arr.std())
                mlflow.log_metric(f"ci95_lo_{k}", lo)
                mlflow.log_metric(f"ci95_hi_{k}", hi)
                print(f"  {METRIC_LABELS[k]:20s}: {m:.4f} ± {arr.std():.4f}  "
                      f"95% CI [{lo:.4f}, {hi:.4f}]")

            all_results[variant_name] = {k: np.array(fold_metrics[k]) for k in METRICS_KEYS}

    # ── statistical comparisons ──
    stat_save = os.path.join(SAVE_ROOT, "stats")
    os.makedirs(stat_save, exist_ok=True)

    print(f"\n\n{'='*70}")
    print(f"  STATISTICAL ANALYSIS  (reference: {FULL_MODEL_NAME})")
    print(f"{'='*70}")

    with mlflow.start_run(run_name="statistical_analysis"):
        stat_rows = run_statistics(all_results, FULL_MODEL_NAME, stat_save)

        # log all stats to MLflow
        for row in stat_rows:
            prefix = f"{row['metric']}_{row['ref']}_vs_{row['variant']}"
            mlflow.log_metric(f"tstat_{prefix}",   row["t_stat"])
            mlflow.log_metric(f"pval_{prefix}",    row["p_val"])
            mlflow.log_metric(f"ci_lo_{prefix}",   row["ci_lo"])
            mlflow.log_metric(f"ci_hi_{prefix}",   row["ci_hi"])
            mlflow.log_metric(f"cohens_d_{prefix}", row["cohens_d"])

    # ── print final ablation table ──
    print(f"\n\n{'='*70}")
    print("  ABLATION SUMMARY TABLE")
    print(f"{'='*70}")
    header = f"{'Variant':<25}" + "".join(f"{METRIC_LABELS[k]:>16}" for k in METRICS_KEYS)
    print(header)
    print("-" * len(header))

    for variant_name, res in all_results.items():
        row = f"{variant_name:<25}"
        for k in METRICS_KEYS:
            row += f"{np.mean(res[k]):>16.4f}"
        print(row)

    print("\nDone. All masks, Bland-Altman plots, and metrics logged to MLflow.")


if __name__ == "__main__":
    main()