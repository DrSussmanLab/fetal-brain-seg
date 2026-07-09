import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import torch
import numpy as np
import mlflow
import nibabel as nib
import torch.nn.functional as F
from scipy import stats
from itertools import combinations

from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, HausdorffDistanceMetric, ConfusionMatrixMetric
from monai.networks.utils import one_hot
from sklearn.model_selection import KFold

from preprocess import val_transforms
from models import get_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

mlflow.set_experiment("FetalMultiSegmentation_Evaluation")

NUM_CLASSES = 3          # 0 = background, 1 = brain, 2 = external CSF
CLASS_NAMES = ["background", "brain", "external_csf"]

# -----------------------------
# Load dataset
# -----------------------------

def load_files(data_path):
    samples = os.listdir(data_path)
    image_files = [os.path.join(data_path, s, f"{s}.images.nii") for s in samples]
    label_files = [os.path.join(data_path, s, f"{s}.labels.nii") for s in samples]
    image_files.sort()
    label_files.sort()
    return image_files, label_files


data_path = config.BRAIN_SEG_DATA_PATH
image_paths, label_paths = load_files(data_path)

data_dicts = [
    {"image": img, "label": lbl}
    for img, lbl in zip(image_paths, label_paths)
]

# -----------------------------
# Per-class IoU
# -----------------------------

def compute_iou_per_class(pred_onehot, target_onehot, num_classes):
    """
    pred_onehot, target_onehot: (1, C, H, W, D) float tensors
    Returns list of IoU per class.
    """
    ious = []
    for c in range(num_classes):
        p = pred_onehot[0, c].bool()
        t = target_onehot[0, c].bool()
        intersection = (p & t).sum().float()
        union = (p | t).sum().float()
        ious.append((intersection / union).item() if union > 0 else 1.0)
    return ious  # length = num_classes

# -----------------------------
# Per-class volume difference using ORIGINAL-SPACE prediction
# Volume(L) = num_voxels * voxel_volume_mm3 / 1_000_000
# -----------------------------

def compute_volume_litres(mask_np, voxel_dims):
    """
    mask_np : binary numpy array in original image space
    voxel_dims : tuple/array of (dx, dy, dz) in mm
    Returns volume in litres.
    """
    voxel_vol_mm3 = float(np.prod(voxel_dims))
    n_voxels = mask_np.sum()
    return n_voxels * voxel_vol_mm3 / 1_000_000.0


def compute_volume_difference_per_class(pred_orig_np, label_orig_np, voxel_dims, num_classes):
    """
    pred_orig_np, label_orig_np : integer-label numpy arrays in original space (H, W, D)
    Returns list of absolute % volume differences per class.
    """
    vol_diffs = []
    for c in range(num_classes):
        pred_mask = (pred_orig_np == c).astype(np.float32)
        gt_mask   = (label_orig_np == c).astype(np.float32)

        pred_vol = compute_volume_litres(pred_mask, voxel_dims)
        gt_vol   = compute_volume_litres(gt_mask,   voxel_dims)

        if gt_vol == 0:
            vol_diffs.append(0.0)
        else:
            vol_diffs.append(abs(pred_vol - gt_vol) / gt_vol * 100.0)
    return vol_diffs  # length = num_classes

# -----------------------------
# KFold split
# -----------------------------

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

MODELS = ['unet', 'attention_unet', 'segresnet', 'dynunet', 'triattention']

# Store per-fold, per-class scores for every model  →  for t-tests later
# Structure: all_results[model_name][metric_name] = list of (num_folds,) arrays, one per class
#            e.g. all_results["unet"]["dice"] shape equivalent: [fold0_classlist, fold1_classlist, ...]
all_results = {}   # all_results[model][metric] = np.array(shape: n_folds x num_classes)

for model_name in MODELS:

    with mlflow.start_run(run_name=f"{model_name}_evaluation"):

        # Accumulators: shape will be (n_folds, num_classes) after stacking
        fold_dice    = []   # each entry: list of length num_classes
        fold_hd95    = []
        fold_sens    = []
        fold_spec    = []
        fold_prec    = []
        fold_iou     = []
        fold_vol_diff= []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(data_dicts)):

            print(f"\nEvaluating {model_name}  —  Fold {fold + 1}")

            val_files = [data_dicts[i] for i in val_idx]

            val_dataset = CacheDataset(
                data=val_files,
                transform=val_transforms,
                cache_rate=0.2
            )
            val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

            save_dir = f"saved_masks/{model_name}/fold_{fold + 1}"
            os.makedirs(save_dir, exist_ok=True)

            # ------------------------------------------------------------------
            # Per-class MONAI metrics  (include_background=True → index 0 = bg)
            # ------------------------------------------------------------------
            dice_metric = DiceMetric(
                include_background=True,
                reduction="mean_batch"   # returns per-class mean over samples
            )
            hd95_metric = HausdorffDistanceMetric(
                include_background=True,
                percentile=95,
                reduction="mean_batch"
            )
            conf_metric = ConfusionMatrixMetric(
                metric_name=["sensitivity", "specificity", "precision"],
                include_background=True,
                reduction="mean_batch"
            )

            model = get_model(model_name).to(device)
            model_path = f"{model_name}_best_fold{fold}.pth"
            print(f"  Loading: {model_path}")
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()

            dice_metric.reset()
            hd95_metric.reset()
            conf_metric.reset()

            # Per-sample IoU and volume diff (averaged over samples per fold)
            sample_iou     = []   # each: list of num_classes values
            sample_vol_diff= []   # each: list of num_classes values

            with torch.no_grad():

                for batch in val_loader:

                    x = batch["image"].to(device)
                    y = batch["label"].to(device)   # (1, 1, H, W, D) integer labels

                    # ---- Forward pass ----------------------------------------
                    pred_logits = sliding_window_inference(
                        inputs=x,
                        roi_size=(128, 128, 64),
                        sw_batch_size=1,
                        predictor=model,
                        overlap=0.5
                    )
                    if isinstance(pred_logits, tuple):
                        pred_logits = pred_logits[0]
                    # pred_logits: (1, NUM_CLASSES, H, W, D)

                    # Argmax → integer class labels
                    pred_class = torch.argmax(pred_logits, dim=1, keepdim=True)  # (1,1,H,W,D)

                    # One-hot for MONAI metrics  →  (1, C, H, W, D)
                    pred_onehot = one_hot(pred_class, num_classes=NUM_CLASSES)
                    y_onehot    = one_hot(y.long(),   num_classes=NUM_CLASSES)

                    # ---- MONAI metrics ----------------------------------------
                    dice_metric(y_pred=pred_onehot, y=y_onehot)
                    hd95_metric(y_pred=pred_onehot, y=y_onehot)
                    conf_metric(y_pred=pred_onehot, y=y_onehot)

                    # ---- Per-class IoU (on cropped-space prediction) -----------
                    iou_classes = compute_iou_per_class(pred_onehot, y_onehot, NUM_CLASSES)
                    sample_iou.append(iou_classes)

                    # Upsample prediction to original image space
                    img_orig_path = batch["image"].meta["filename_or_obj"][0]
                    img_orig_nii  = nib.load(img_orig_path)
                    img_orig_np   = img_orig_nii.get_fdata()
                    target_shape  = img_orig_np.shape          # (H_orig, W_orig, D_orig)
                    affine        = img_orig_nii.affine
                    voxel_dims    = np.abs(np.diag(affine)[:3])

                    # ---- Reverse the Transposed(indices=(0,1,3,2)) applied during val_transforms ----
                    # That swap was on spatial dims 2↔3 (tensor dims 2,3 = spatial dims 1,2, i.e. W↔D).
                    # pred_class is (1, 1, H, W, D) in transposed space → reverse to (1, 1, H, D, W)
                    pred_class_untransposed = pred_class.permute(0, 1, 2, 4, 3)  # swap last two spatial dims back

                    # Also reverse ground-truth for volume difference computation
                    y_untransposed = y.permute(0, 1, 2, 4, 3)

                    # Now upsample to original shape (which is in un-transposed space)
                    pred_class_up = F.interpolate(
                        pred_class_untransposed.float(),
                        size=target_shape,
                        mode="nearest"
                    )
                    pred_orig_np = pred_class_up[0, 0].cpu().numpy().astype(np.int32)

                    y_up = F.interpolate(
                        y_untransposed.float(),
                        size=target_shape,
                        mode="nearest"
                    )
                    y_orig_np = y_up[0, 0].cpu().numpy().astype(np.int32)

                    # Save prediction in original space
                    filename = os.path.basename(img_orig_path).replace(".images.nii", "")
                    nib.save(
                        nib.Nifti1Image(pred_orig_np, affine),
                        os.path.join(save_dir, f"{filename}_pred_orig.nii.gz")
                    )

                    # ---- Per-class volume difference (original space) ----------
                    vd_classes = compute_volume_difference_per_class(
                        pred_orig_np, y_orig_np, voxel_dims, NUM_CLASSES
                    )
                    sample_vol_diff.append(vd_classes)

            # ------------------------------------------------------------------
            # Aggregate MONAI metrics  →  shape: (num_classes,)
            # ------------------------------------------------------------------
            dice_per_class = dice_metric.aggregate().cpu().numpy()   # (C,)
            hd95_per_class = hd95_metric.aggregate().cpu().numpy()   # (C,)

            conf_results   = conf_metric.aggregate()                 # list of 3 tensors
            sens_per_class = conf_results[0].cpu().numpy()
            spec_per_class = conf_results[1].cpu().numpy()
            prec_per_class = conf_results[2].cpu().numpy()

            # Average IoU and vol-diff over samples, keep per-class
            iou_per_class      = np.mean(sample_iou,      axis=0)  # (C,)
            vol_diff_per_class = np.mean(sample_vol_diff, axis=0)  # (C,)

            fold_dice.append(dice_per_class)
            fold_hd95.append(hd95_per_class)
            fold_sens.append(sens_per_class)
            fold_spec.append(spec_per_class)
            fold_prec.append(prec_per_class)
            fold_iou.append(iou_per_class)
            fold_vol_diff.append(vol_diff_per_class)

            # Per-class printout for this fold
            print(f"  {'Class':<18} {'Dice':>6} {'IoU':>6} {'Sens':>6} {'Spec':>6} {'Prec':>6} {'HD95':>8} {'VolDiff%':>9}")
            for c, cname in enumerate(CLASS_NAMES):
                print(f"  {cname:<18} "
                      f"{dice_per_class[c]:>6.4f} "
                      f"{iou_per_class[c]:>6.4f} "
                      f"{sens_per_class[c]:>6.4f} "
                      f"{spec_per_class[c]:>6.4f} "
                      f"{prec_per_class[c]:>6.4f} "
                      f"{hd95_per_class[c]:>8.4f} "
                      f"{vol_diff_per_class[c]:>9.2f}")

        # ------------------------------------------------------------------
        # Stack folds → (n_folds, num_classes)
        # ------------------------------------------------------------------
        fold_dice     = np.array(fold_dice)
        fold_hd95     = np.array(fold_hd95)
        fold_sens     = np.array(fold_sens)
        fold_spec     = np.array(fold_spec)
        fold_prec     = np.array(fold_prec)
        fold_iou      = np.array(fold_iou)
        fold_vol_diff = np.array(fold_vol_diff)

        # Save for t-tests
        all_results[model_name] = {
            "dice":     fold_dice,
            "hd95":     fold_hd95,
            "sens":     fold_sens,
            "spec":     fold_spec,
            "prec":     fold_prec,
            "iou":      fold_iou,
            "vol_diff": fold_vol_diff,
        }

        # ------------------------------------------------------------------
        # Log per-class mean/std to MLflow
        # ------------------------------------------------------------------
        for c, cname in enumerate(CLASS_NAMES):
            mlflow.log_metric(f"mean_dice_{cname}",        np.mean(fold_dice[:, c]))
            mlflow.log_metric(f"std_dice_{cname}",         np.std(fold_dice[:, c]))
            mlflow.log_metric(f"mean_hd95_{cname}",        np.mean(fold_hd95[:, c]))
            mlflow.log_metric(f"std_hd95_{cname}",         np.std(fold_hd95[:, c]))
            mlflow.log_metric(f"mean_sensitivity_{cname}", np.mean(fold_sens[:, c]))
            mlflow.log_metric(f"std_sensitivity_{cname}",  np.std(fold_sens[:, c]))
            mlflow.log_metric(f"mean_specificity_{cname}", np.mean(fold_spec[:, c]))
            mlflow.log_metric(f"std_specificity_{cname}",  np.std(fold_spec[:, c]))
            mlflow.log_metric(f"mean_precision_{cname}",   np.mean(fold_prec[:, c]))
            mlflow.log_metric(f"std_precision_{cname}",    np.std(fold_prec[:, c]))
            mlflow.log_metric(f"mean_iou_{cname}",         np.mean(fold_iou[:, c]))
            mlflow.log_metric(f"std_iou_{cname}",          np.std(fold_iou[:, c]))
            mlflow.log_metric(f"mean_vol_diff_{cname}",    np.mean(fold_vol_diff[:, c]))
            mlflow.log_metric(f"std_vol_diff_{cname}",     np.std(fold_vol_diff[:, c]))

        # ------------------------------------------------------------------
        # Final summary printout
        # ------------------------------------------------------------------
        print(f"\n{'='*70}")
        print(f"Model: {model_name}  —  Cross-Validation Summary (mean ± std over folds)")
        print(f"{'='*70}")
        print(f"{'Metric':<20}", end="")
        for cname in CLASS_NAMES:
            print(f"  {cname:^22}", end="")
        print()
        print("-" * 70)

        metrics_display = [
            ("Dice",         fold_dice),
            ("IoU",          fold_iou),
            ("Sensitivity",  fold_sens),
            ("Specificity",  fold_spec),
            ("Precision",    fold_prec),
            ("HD95",         fold_hd95),
            ("Vol Diff %",   fold_vol_diff),
        ]
        for mname, arr in metrics_display:
            print(f"{mname:<20}", end="")
            for c in range(NUM_CLASSES):
                val = f"{np.mean(arr[:, c]):.4f} ± {np.std(arr[:, c]):.4f}"
                print(f"  {val:^22}", end="")
            print()
        print("=" * 70)

# ==========================================================================
# EXTENDED STATISTICS: SHAPIRO + PAIRED T-TEST + CI + COHEN'S D + BLAND-ALTMAN
# ==========================================================================

import os
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

print("\n" + "=" * 80)
print("EXTENDED PAIRWISE STATISTICS (vs reference model)")
print("=" * 80)

REF_MODEL = "triattention"
OTHER_MODELS = [m for m in MODELS if m != REF_MODEL]

METRIC_NAMES = ["dice", "hd95", "sens", "spec", "prec", "iou", "vol_diff"]
METRIC_LABELS = {
    "dice": "Dice",
    "hd95": "HD95",
    "sens": "Sensitivity",
    "spec": "Specificity",
    "prec": "Precision",
    "iou": "IoU",
    "vol_diff": "Volume Diff %",
}

alpha = 0.05
alpha_bonf = alpha / len(OTHER_MODELS)

print(f"Bonferroni-corrected alpha: {alpha_bonf:.4f}")

# -----------------------------
# Cohen's d (paired)
# -----------------------------
def cohens_d_paired(x, y):
    diff = x - y
    return diff.mean() / (diff.std(ddof=1) + 1e-8)

# -----------------------------
# Bland-Altman plot
# -----------------------------
def bland_altman(x, y, title, save_path):
    diff = x - y
    mean = (x + y) / 2

    md = np.mean(diff)
    sd = np.std(diff, ddof=1)
    loa_upper = md + 1.96 * sd
    loa_lower = md - 1.96 * sd

    plt.figure()
    plt.scatter(mean, diff)
    plt.axhline(md, linestyle="--")
    plt.axhline(loa_upper, linestyle="--")
    plt.axhline(loa_lower, linestyle="--")
    plt.title(title)
    plt.xlabel("Mean of methods")
    plt.ylabel("Difference")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

# -----------------------------
# Run stats
# -----------------------------
for metric in METRIC_NAMES:
    print(f"\n--- {METRIC_LABELS[metric]} ---")

    for c, cname in enumerate(CLASS_NAMES):
        print(f"\nClass: {cname}")
        print(f"{'Model':<22} {'Shapiro p':>10} {'t-stat':>10} {'p-value':>12} {'CI95%':>25} {'d':>8} {'sig':>6}")
        print("-" * 110)

        for m in OTHER_MODELS:

            x = all_results[m][metric][:, c]
            y = all_results[REF_MODEL][metric][:, c]

            # -----------------------------
            # Shapiro-Wilk normality test (on differences)
            # -----------------------------
            diff = x - y
            shapiro_stat, shapiro_p = stats.shapiro(diff)

            # -----------------------------
            # Paired t-test
            # -----------------------------
            t_stat, p_val = stats.ttest_rel(x, y, nan_policy="omit")

            # -----------------------------
            # 95% CI of differences
            # -----------------------------
            mean_diff = np.mean(diff)
            sem = stats.sem(diff)
            ci_low, ci_high = stats.t.interval(
                0.95, len(diff) - 1, loc=mean_diff, scale=sem
            )

            # -----------------------------
            # Cohen's d
            # -----------------------------
            d = cohens_d_paired(x, y)

            sig = "YES" if p_val < alpha_bonf else "NO"

            print(f"{m:<22} {shapiro_p:>10.4f} {t_stat:>10.4f} {p_val:>12.4f} "
                  f"[{ci_low:.4f}, {ci_high:.4f}] {d:>8.3f} {sig:>6}")

            # -----------------------------
            # Bland-Altman plot
            # -----------------------------
            save_path = (
                f"./ablation_outputs/stats/bland_altman/"
                f"{metric}_{m}_vs_{REF_MODEL}_class{c}.png"
            )

            bland_altman(
                x, y,
                title=f"{metric} BA: {m} vs {REF_MODEL} ({cname})",
                save_path=save_path
            )