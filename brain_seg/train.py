import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import torch
import torch.nn.functional as F
import numpy as np

from sklearn.model_selection import KFold

from monai.data import CacheDataset, DataLoader
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from preprocess import train_transforms, val_transforms
import mlflow
import mlflow.pytorch
from triatt import AttentionUNetDeepSupervision
from metrics import deep_supervision_loss, segmentation_loss
from monai.inferers import sliding_window_inference
from models import get_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mlflow.set_experiment('FetalMultiStructureSegmentation')

# -----------------------------
# Load data
# -----------------------------

def load_files(data_path):

    samples = os.listdir(data_path)

    image_files = [os.path.join(data_path, s, f"{s}.images.nii") for s in samples]
    label_files = [os.path.join(data_path, s, f"{s}.labels.nii") for s in samples]

    image_files.sort()
    label_files.sort()

    return image_files, label_files

import nibabel as nib
import matplotlib.pyplot as plt
import random
from monai.metrics import DiceMetric
dice_metric = DiceMetric(
    include_background=True,
    reduction="mean_batch",
    get_not_nans=False,
    num_classes=3
)

def resize_label_like(label, pred):
    return F.interpolate(label.float(), size=pred.shape[2:], mode="nearest").long()

def log_3d_segmentation_grid(image, label, pred, epoch, sample_id):

    img = image[0,0].detach().cpu().numpy()
    lbl = label[0,0].detach().cpu().numpy()
    pred_label = torch.argmax(pred, dim=1)
    prd = pred_label[0].detach().cpu().numpy().astype(np.float32)

    z_slices = [
        img.shape[2] // 4,
        img.shape[2] // 2,
        3 * img.shape[2] // 4
    ]

    fig, axes = plt.subplots(3, 3, figsize=(9,9))

    for col, z in enumerate(z_slices):

        # MRI
        axes[0, col].imshow(img[:,:,z], cmap="gray")
        axes[0, col].set_title(f"Slice {z}")
        axes[0, col].axis("off")

        # Ground Truth
        axes[1, col].imshow(img[:,:,z], cmap="gray")
        axes[1, col].imshow(lbl[:,:,z], cmap="jet", alpha=0.4)
        axes[1, col].axis("off")

        # Prediction
        axes[2, col].imshow(img[:,:,z], cmap="gray")
        axes[2, col].imshow(prd[:,:,z], cmap="jet", alpha=0.4)
        axes[2, col].axis("off")

    axes[0,0].set_ylabel("MRI", fontsize=12)
    axes[1,0].set_ylabel("Ground Truth", fontsize=12)
    axes[2,0].set_ylabel("Prediction", fontsize=12)

    plt.tight_layout()

    mlflow.log_figure(fig, f"val_grids/epoch_{epoch}_sample_{sample_id}.png")

    plt.close()



import imageio
import matplotlib.pyplot as plt
import numpy as np
import os
import mlflow


# def log_3d_segmentation_gif(image, label, pred, epoch, sample_id):

#     img = image[0,0].cpu().numpy()
#     lbl = label[0,0].cpu().numpy()
#     prd = pred[0,0].detach().cpu().numpy()

#     prd = (prd > 0.5).astype(np.float32)

#     frames = []

#     for z in range(img.shape[2]):

#         fig = plt.figure(figsize=(4,4))

#         plt.imshow(img[:,:,z], cmap="gray")
#         plt.imshow(prd[:,:,z], cmap="jet", alpha=0.4)

#         plt.axis("off")
#         plt.title(f"Slice {z}")

#         fig.canvas.draw()

#         frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
#         frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))

#         # IMPORTANT FIX
#         frame = np.ascontiguousarray(frame.astype(np.uint8))

#         frames.append(frame)

#         plt.close(fig)

#     gif_path = f"temp_pred_epoch{epoch}_sample{sample_id}.gif"

#     imageio.mimsave(
#     gif_path,
#     frames,
#     format="GIF",
#     duration=0.05,
#     palettesize=256,
#     subrectangles=False
#     )

#     mlflow.log_artifact(gif_path, artifact_path="val_gifs")

#     os.remove(gif_path)

data_path = config.BRAIN_SEG_DATA_PATH

image_paths, label_paths = load_files(data_path)
print(len(image_paths))

data_dicts = [
    {"image": img, "label": lbl}
    for img, lbl in zip(image_paths, label_paths)
]


# def create_multiscale_labels(label):
#     label = label.float()  

#     label128 = F.interpolate(label, size=(128,128,32), mode="nearest")
#     label64  = F.interpolate(label, size=(64,64,16), mode="nearest")
#     label32  = F.interpolate(label, size=(32,32,8), mode="nearest")

#     return (
#         label.long(),        
#         label128.long(),
#         label64.long(),
#         label32.long()
#     )


# -----------------------------
# 5 Fold Cross Validation
# -----------------------------

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

num_epochs = 100
# MODELS = ["unet", "segresnet", "dynunet", "attention_unet", 'triattention']
# MODELS = ['unet']
MODELS = ['triattention']

# MODELS = ['swinunetr', 'unetr', 'vnet']
for model_name in MODELS:

    with mlflow.start_run(run_name=model_name):

        mlflow.log_param("model", model_name)
        mlflow.log_param("n_folds", 5)
        fold_dices = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(data_dicts)):

            with mlflow.start_run(run_name=f"fold_{fold+1}", nested=True):
                

                print(f"\n===== Fold {fold+1} =====")
                mlflow.log_params({
                "epochs": num_epochs,
                "learning_rate": 1e-4,
                "batch_size": 1,
                "optimizer": "Adam",
                "architecture": model_name,
                "input_size": "128x128x64",
                "deep_supervision": model_name == "triattention"
            })

                train_files = [data_dicts[i] for i in train_idx]
                val_files   = [data_dicts[i] for i in val_idx]


                train_dataset = CacheDataset(
                    data=train_files,
                    transform=train_transforms,
                    cache_rate=0.2
                )

                val_dataset = CacheDataset(
                    data=val_files,
                    transform=val_transforms,
                    cache_rate=0.2
                )

                # show_transformed_samples(train_dataset, num_samples=3)
                # show_transformed_samples(val_dataset, num_samples=3)


                train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=0)
                val_loader   = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)


                # -----------------------------
                # Model
                # -----------------------------

                model = get_model(model_name).to(device)

                def inference_model(x):

                    out = model(x)

                    if isinstance(out, tuple):
                        return out[0]  

                    return out

                optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
                patience = 15
                epochs_without_improvement = 0
                best_dice = 0
                mlflow.log_param("early_stopping_patience", patience)

                for epoch in range(num_epochs):
                    model.train()
                    train_loss = 0
                    

                    for batch_idx, batch in enumerate(train_loader):
                        x = batch["image"].to(device)
                        y = batch["label"].to(device)

                        optimizer.zero_grad()

                        out = model(x)

                        if isinstance(out, tuple):
                            p_full, p128, p64, p32 = out
                            y_full = resize_label_like(y, p_full)
                            y128 = resize_label_like(y, p128)
                            y64 = resize_label_like(y, p64)
                            y32 = resize_label_like(y, p32)
                            # print("p_full", p_full.shape)
                            # print("p128", p128.shape)
                            # print("p64", p64.shape)
                            # print("p32", p32.shape)
                            # print("y", y.shape)

                            loss = deep_supervision_loss(
                                (p_full, p128, p64, p32),
                                (y_full, y128, y64, y32)
                            )

                        else:

                            p_full = out
                            loss = segmentation_loss(p_full, y)

                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item()

                    train_loss /= len(train_loader)
                    print(f"Epoch {epoch+1}/{num_epochs} - Avg train loss: {train_loss:.4f}")
                    mlflow.log_metric("train_loss", train_loss, step=epoch)


                    # -----------------------------
                    # Validation
                    # -----------------------------

                    model.eval()

                    dice_scores=[]
                    dice_metric.reset()
                    with torch.no_grad():
                        for i, batch in enumerate(val_loader):
                            x = batch["image"].to(device)
                            y = batch["label"].to(device)
                            # print(f"Label unique values: {torch.unique(y)}")

                            pred = sliding_window_inference(
                                inputs=x,
                                roi_size=(128,128,64),
                                sw_batch_size=1,
                                predictor=inference_model,
                                overlap=0.5
                            )

                            # SIMPLIFIED: DiceMetric(num_classes=3) handles argmax automatically
                            pred_label = torch.argmax(pred, dim=1, keepdim=True)
                            dice_metric(y_pred=pred_label, y=y)

                            if i == 0 and epoch % 5 == 0:
                                log_3d_segmentation_grid(x, y, pred, epoch, i)

                    dice_scores = dice_metric.aggregate()  # [3] = [bg, brain, csf]
                    mean_dice = torch.mean(dice_scores).item()  # Average = your main metric
                    dice_metric.reset()

                    class_names = ["background", "brain", "external_csf"]
                    dice_scores_np = dice_scores.cpu().numpy()
                    for class_idx, dice_score in enumerate(dice_scores_np):
                        class_name = class_names[class_idx]
                        mlflow.log_metric(f"dice_{class_name}", float(dice_score), step=epoch)

                    # Log mean dice (your original metric)
                    mlflow.log_metric("val_dice", mean_dice, step=epoch)

                    print(f"Epoch {epoch+1} Dice per class: {dice_scores_np}")
                    print(f"Epoch {epoch+1} Mean Dice: {mean_dice:.4f}")

                    if mean_dice > best_dice:
                        best_dice = mean_dice
                        epochs_without_improvement = 0

                        torch.save(model.state_dict(), f"{model_name}_best_fold{fold}.pth")
                        mlflow.pytorch.log_model(model, "model")
                    else:
                        epochs_without_improvement += 1

                    if epochs_without_improvement >= patience:
                        print(f"Early stopping triggered after {epoch+1} epochs")
                        break

                print("Best Dice Fold", fold+1, ":", best_dice)

                mlflow.log_metric("best_val_dice", best_dice)

                fold_dices.append(best_dice)
                
        mean_dice = np.mean(fold_dices)
        std_dice = np.std(fold_dices)

        mlflow.log_metric("mean_dice_cv", mean_dice)
        mlflow.log_metric("std_dice_cv", std_dice)
        print("\n==============================")
        print("Model:", model_name)
        print("Fold Dices:", fold_dices)
        print("Mean Dice:", mean_dice)
        print("Std Dice:", std_dice)
        print("==============================\n")

            