import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import subprocess
import numpy as np
import SimpleITK as sitk
import torch
import matplotlib.pyplot as plt

from monai.metrics import DiceMetric, HausdorffDistanceMetric, ConfusionMatrixMetric

# -----------------------------
# Paths
# -----------------------------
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
from sklearn.model_selection import train_test_split

all_samples = data_dicts
subset, _ = train_test_split(all_samples, test_size=0.8, random_state=42)
data_dicts = subset
OUT_DIR = "./skullstrip_results"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Metrics
# -----------------------------
dice_metric = DiceMetric(include_background=True, reduction="mean")
hd95_metric = HausdorffDistanceMetric(include_background=True, percentile=95)

conf_metric = ConfusionMatrixMetric(
    metric_name=["sensitivity", "specificity", "precision"],
    include_background=True,
    reduction="mean"
)

# -----------------------------
# Helpers
# -----------------------------
def load_nifti(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    return arr, img


def save_nifti(arr, ref_img, path):
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref_img)
    sitk.WriteImage(img, path)


def binarize(arr):
    return (arr > 0).astype(np.uint8)


def compute_iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return 1.0 if union == 0 else inter / union


def volume_diff(pred, gt):
    pv = pred.sum()
    gv = gt.sum()
    return 0 if gv == 0 else abs(pv - gv) / gv * 100


def save_overlay(image, gt, pred, out_path):
    z = image.shape[0] // 2

    plt.figure(figsize=(10,5))

    plt.subplot(1,3,1)
    plt.imshow(image[z], cmap="gray")
    plt.title("Image")

    plt.subplot(1,3,2)
    plt.imshow(image[z], cmap="gray")
    plt.imshow(gt[z], alpha=0.4)
    plt.title("GT")

    plt.subplot(1,3,3)
    plt.imshow(image[z], cmap="gray")
    plt.imshow(pred[z], alpha=0.4)
    plt.title("Prediction")

    plt.savefig(out_path)
    plt.close()


# -----------------------------
# Skull-stripping methods
# -----------------------------
def run_robex(input_path, out_prefix):
    robex_dir = config.ROBEX_DIR
    if not robex_dir:
        raise EnvironmentError("ROBEX_DIR is not set in .env")

    brain = f"{out_prefix}_brain.nii.gz"
    mask = f"{out_prefix}_mask.nii.gz"

    subprocess.run(
        [
            "./runROBEX.sh",
            input_path,
            brain,
            mask
        ],
        cwd=robex_dir,  
        check=True
    )

    return mask

import os

def preprocess_for_fsl(input_path):
    img = sitk.ReadImage(input_path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)

    # normalize safely
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    arr = arr * 1000

    # rebuild clean image (THIS FIXES FSL)
    new_img = sitk.GetImageFromArray(arr)
    new_img.SetSpacing(img.GetSpacing())  # keep spacing only

    out_path = "/tmp/fsl_input.nii.gz"   # 🔥 avoid path issues entirely
    sitk.WriteImage(new_img, out_path)

    return out_path

def run_fsl(input_path, out_prefix):

    input_path = preprocess_for_fsl(input_path)

    out = f"{out_prefix}_bet"

    fsl_dir = config.FSLDIR
    if not fsl_dir:
        raise EnvironmentError("FSLDIR is not set in .env")

    cmd = f"""
    export FSLDIR={fsl_dir}
    source $FSLDIR/etc/fslconf/fsl.sh
    bet "{input_path}" "{out}" -m -f 0.2
    """

    subprocess.run(cmd, shell=True, executable="/bin/bash", check=True)

    return f"{out}_mask.nii.gz"


def run_hdbet(input_path, out_prefix):
    output_file = f"{out_prefix}_hdbet.nii.gz"

    subprocess.run([
        "hd-bet",
        "-i", input_path,
        "-o", output_file,
        # "-device", "cpu",
        # # "-mode", "fast",  
        # "--disable_tta"      
    ], check=True)

    return output_file


# -----------------------------
# Main loop
# -----------------------------
methods = {
    # "robex": run_robex,
    "fsl": run_fsl,
    "hdbet": run_hdbet
}

results = {m: [] for m in methods}

for sample in data_dicts:

    img_path = sample["image"]
    gt_path = sample["label"]

    fname = os.path.basename(img_path).replace(".images.nii", "")

    print("Processing:", fname)

    image, ref = load_nifti(img_path)
    gt, _ = load_nifti(gt_path)
    gt = binarize(gt)

    for method, func in methods.items():

        try:
            out_prefix = os.path.join(OUT_DIR, f"{method}_{fname}")

            mask_path = func(img_path, out_prefix)

            pred, _ = load_nifti(mask_path)
            pred = binarize(pred)

            pred_t = torch.tensor(pred)[None, None]
            gt_t = torch.tensor(gt)[None, None]

            dice_metric(pred_t, gt_t)
            hd95_metric(pred_t, gt_t)
            conf_metric(pred_t, gt_t)

            dice = dice_metric.aggregate().item()
            hd95 = hd95_metric.aggregate().item()
            sens, spec, prec = conf_metric.aggregate()

            iou = compute_iou(pred, gt)
            vd = volume_diff(pred, gt)

            results[method].append([
                dice, hd95,
                sens.item(), spec.item(), prec.item(),
                iou, vd
            ])

            dice_metric.reset()
            hd95_metric.reset()
            conf_metric.reset()

            save_nifti(pred, ref, out_prefix + "_pred.nii.gz")
            # save_overlay(image, gt, pred, out_prefix + "_overlay.png")

        except Exception as e:
            print(f"{method} failed on {fname}: {e}")

# -----------------------------
# Summary
# -----------------------------
for method in methods:

    arr = np.array(results[method])

    print("\n====================")
    print(method)

    print(f"Dice: {arr[:,0].mean():.4f} ± {arr[:,0].std():.4f}")
    print(f"HD95: {arr[:,1].mean():.4f} ± {arr[:,1].std():.4f}")
    print(f"Sens: {arr[:,2].mean():.4f} ± {arr[:,2].std():.4f}")
    print(f"Spec: {arr[:,3].mean():.4f} ± {arr[:,3].std():.4f}")
    print(f"Prec: {arr[:,4].mean():.4f} ± {arr[:,4].std():.4f}")
    print(f"IoU:  {arr[:,5].mean():.4f} ± {arr[:,5].std():.4f}")
    print(f"VolD: {arr[:,6].mean():.2f} ± {arr[:,6].std():.2f}")