import torch
import torch.nn as nn
from monai.losses import DiceFocalLoss


NUM_CLASSES = 3  # 0=background, 1=brain, 2=external_csf


class MultiClassCombinedLoss(nn.Module):
    def __init__(
        self,
        include_background=True,
        gamma=2.0,
        lambda_dice=1.0,
        lambda_focal=1.0,
        alpha=None,
    ):
        super().__init__()

        self.loss = DiceFocalLoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
            gamma=gamma,
            lambda_dice=lambda_dice,
            lambda_focal=lambda_focal,
            alpha=alpha,
        )

    def forward(self, y_pred, y_true):
        if y_true.ndim == y_pred.ndim - 1:
            y_true = y_true.unsqueeze(1)

        y_true = y_true.long()
        return self.loss(y_pred, y_true)


combined_loss = MultiClassCombinedLoss(
    include_background=True,
    gamma=2.0,
    lambda_dice=1.0,
    lambda_focal=1.0,
    alpha=None,
)


def deep_supervision_loss(preds, targets):
    pred_full, pred128, pred64, pred32 = preds
    y_full, y128, y64, y32 = targets

    loss = (
        1.0 * combined_loss(pred_full, y_full)
        + 0.8 * combined_loss(pred128, y128)
        + 0.4 * combined_loss(pred64, y64)
        + 0.125 * combined_loss(pred32, y32)
    )
    return loss


def segmentation_loss(pred, target):
    return combined_loss(pred, target)