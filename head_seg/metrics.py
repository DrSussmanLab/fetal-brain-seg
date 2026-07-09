import torch
import torch.nn as nn
import torch.nn.functional as F

class ForegroundDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        # Handle channel-first MONAI tensors: squeeze target channel if present
        if y_true.shape[1] == 1:
            y_true = y_true.squeeze(1)  # [B, H, W, D]
        
        # Create fg_mask matching y_pred's spatial dims (broadcast across pred channels)
        fg_mask = (y_true > 0).float()  # [B, H, W, D]
        fg_mask = fg_mask.unsqueeze(1)   # [B, 1, H, W, D] - broadcasts to pred's channels
        
        # Flatten all with matching shapes
        y_pred_flat = y_pred.flatten(start_dim=1)   # [B, C*H*W*D]
        y_true_flat = y_true.flatten(start_dim=1)   # [B, H*W*D] -> broadcasts
        fg_mask_flat = fg_mask.flatten(start_dim=1) # [B, H*W*D] -> broadcasts
        
        # Foreground indexing - now shapes match exactly
        y_pred_fg = y_pred_flat[fg_mask_flat.bool()]
        y_true_fg = y_true_flat[fg_mask_flat.bool()]

        if y_true_fg.numel() == 0:
            return torch.tensor(0.0, device=y_pred.device)

        intersection = (y_pred_fg * y_true_fg).sum()
        dice = (2 * intersection + self.smooth) / (
            y_pred_fg.sum() + y_true_fg.sum() + self.smooth
        )

        return 1 - dice

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        # CRITICAL FIX: Ensure y_true has SAME shape as y_pred by squeezing channel dim only
        # y_pred: [B, 1, H, W, D], y_true: [B, 1, H, W, D] -> squeeze y_true to [B, H, W, D]
        # then unsqueeze back to [B, 1, H, W, D] to match y_pred exactly
        orig_true_shape = y_true.shape
        if y_true.shape[1] == 1:
            y_true = y_true.squeeze(1)  # [B, H, W, D]
            y_true = y_true.unsqueeze(1)  # [B, 1, H, W, D] - NOW MATCHES y_pred
        
        # Now shapes match exactly for BCE
        bce = F.binary_cross_entropy(
            y_pred,
            y_true,
            reduction="none"
        )
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()

class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = ForegroundDiceLoss()
        self.focal = FocalLoss()

    def forward(self, y_pred, y_true):

        y_pred = torch.sigmoid(y_pred)

        loss_dice = self.dice(y_pred, y_true)
        loss_focal = self.focal(y_pred, y_true)

        return loss_dice + loss_focal

# Global instance
combined_loss = CombinedLoss()

def deep_supervision_loss(preds, targets):
    pred_full, pred128, pred64, pred32 = preds
    y_full, y128, y64, y32 = targets

    loss = (
        combined_loss(pred_full, y_full)
        + 0.8 * combined_loss(pred128, y128)
        + 0.4 * combined_loss(pred64, y64)
        + 0.125 * combined_loss(pred32, y32)
    )
    return loss

def segmentation_loss(pred, target):
    return combined_loss(pred, target)