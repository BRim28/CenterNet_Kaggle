
import torch.nn.functional as F
import torch
import os

import torch.nn as nn
import matplotlib.pyplot as plt
from datetime import datetime

def _flatten_to_bchw(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dim() == 3:
        return tensor.unsqueeze(1)
    if tensor.dim() == 4:
        return tensor
    if tensor.dim() >= 5:
        b = tensor.shape[0]
        h, w = tensor.shape[-2:]
        return tensor.view(b, -1, h, w)
    raise ValueError(f"Expected tensor with 3+ dims, got {tuple(tensor.shape)}")


def _prepare_pairwise_inputs(Y: torch.Tensor, Y_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    Y = _flatten_to_bchw(Y).float()
    Y_hat = _flatten_to_bchw(Y_hat).float()

    if Y.shape[-2:] != Y_hat.shape[-2:]:
        Y = F.interpolate(Y, size=Y_hat.shape[-2:], mode="nearest")

    if Y.shape[1] == 1 and Y_hat.shape[1] > 1:
        Y = Y.expand(-1, Y_hat.shape[1], -1, -1)
    elif Y_hat.shape[1] == 1 and Y.shape[1] > 1:
        Y_hat = Y_hat.expand(-1, Y.shape[1], -1, -1)
    elif Y.shape[1] != Y_hat.shape[1]:
        raise ValueError(
            f"Channel mismatch for pairwise loss: gt={Y.shape[1]} pred={Y_hat.shape[1]}"
        )

    return Y, Y_hat


def _activate_and_threshold(Y_hat: torch.Tensor, activation: str = "relu", quantile=None) -> torch.Tensor:
    if activation == "relu":
        Y_hat = torch.relu(Y_hat)
    elif activation == "sigmoid":
        Y_hat = torch.sigmoid(Y_hat)
    else:
        raise ValueError(f"Unsupported activation '{activation}'")

    if quantile is not None:
        b, c, h, w = Y_hat.shape
        flat = Y_hat.view(b, c, -1)
        thresh = torch.quantile(flat, quantile, dim=2, keepdim=True).view(b, c, 1, 1)
        Y_hat = Y_hat * (Y_hat >= thresh).float()

    return Y_hat


def containment_loss(Y, Y_hat, activation="relu", quantile=None, debug=None, weight=1.0, dilute_gt=False):
    """
    Pairwise containment over (B, C, H, W):
    For each sample/channel pair, measure how much activated prediction lies in GT.
    Final loss is averaged over channels then batch.
    """
    Y, Y_hat = _prepare_pairwise_inputs(Y, Y_hat)
    Y_hat = _activate_and_threshold(Y_hat, activation=activation, quantile=quantile)
    # if dilute_gt:
    #     # Dilate GT to allow some tolerance for near-misses. This also makes the loss less sparse and easier to optimize.
    #     Y = F.max_pool2d(Y, kernel_size=5, stride=1, padding=2)
    if debug is not None:
        filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S.png")
        if int(filename.split('.')[0].split('-')[-1]) % 2 == 0:
            os.makedirs(debug, exist_ok=True)

            # First sample, first channel
            gt = Y[0, 0].detach().cpu().float().numpy()
            pred = Y_hat[0, 0].detach().cpu().float().numpy()

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            im0 = axes[0].imshow(gt, cmap="hot", vmin=0, vmax=1)
            axes[0].set_title("Y[0,0] (GT)")
            axes[0].axis("off")
            plt.colorbar(im0, ax=axes[0], fraction=0.046)

            im1 = axes[1].imshow(pred, cmap="hot", vmin=0, vmax=1)
            axes[1].set_title("Y_hat[0,0] (Pred)")
            axes[1].axis("off")
            plt.colorbar(im1, ax=axes[1], fraction=0.046)

            plt.tight_layout()
            plt.savefig(os.path.join(debug, filename), dpi=200)
            plt.close(fig)


    numerator = (Y * Y_hat).sum(dim=(-1, -2))
    denominator = Y_hat.sum(dim=(-1, -2)).clamp(min=1e-10) + 1e-10
    ratio = numerator / denominator
    return (1.0 - ratio.mean()) * weight



def spread_loss(Y, Y_hat, activation="relu", quantile=None, weight=1.0):
    """
    Pairwise spread over (B, C, H, W):
    For each sample/channel pair, measure how much GT is covered by activated prediction.
    Final loss is averaged over channels then batch.
    """
    Y, Y_hat = _prepare_pairwise_inputs(Y, Y_hat)
    Y_hat = _activate_and_threshold(Y_hat, activation=activation, quantile=quantile)

    numerator = (Y * Y_hat).sum(dim=(-1, -2))
    denominator = Y.sum(dim=(-1, -2)).clamp(min=1e-10) + 1e-10
    ratio = numerator / denominator
    return (1.0 - ratio.mean()) * weight


def activation_mass_loss(Y, Y_hat, weight=1.0):
    Y, Y_hat = _prepare_pairwise_inputs(Y, Y_hat)
    Y_hat = _activate_and_threshold(Y_hat, activation="sigmoid")
    gt_mass = Y.sum(dim=(1, 2, 3))   # [B]
    pred_mass = Y_hat.sum(dim=(1, 2, 3))        # [B]
    loss = (gt_mass - pred_mass).abs().mean()/ Y[0].numel()**0.5  # Normalize by spatial size and channels
    return loss * weight






def multiscale_bce_loss(preds, gt, pos_weight=10.0, weights=None):
    """
    preds: list of logits tensors
           [(B,1,H,W), (B,1,H/2,W/2), ...]

    gt:    (B,1,H,W) binary mask
    """

    if weights is None:
        weights = [1.0] * len(preds)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight],
                                device=gt.device)
    )

    total_loss = 0.0

    for pred, w in zip(preds, weights):

        gt_scaled = gt
        # F.interpolate(
        #     gt.float(),
        #     size=pred.shape[-2:],
        #     mode="nearest"
        # )

        loss = criterion(pred, gt_scaled)

        total_loss += w * loss

    return total_loss


def dice_loss(logits, targets, eps=1e-6):

    probs = torch.sigmoid(logits)

    intersection = (probs * targets).sum(dim=(1,2,3))
    union = probs.sum(dim=(1,2,3)) + targets.sum(dim=(1,2,3))

    dice = (2 * intersection + eps) / (union + eps)

    return 1 - dice.mean()


def multiscale_seg_loss(
    preds,
    gt,
    pos_weight=1.0,
    bce_weight=1.0,
    dice_weight=1.0,
    scale_weights=None,
):

    if scale_weights is None:
        scale_weights = [1.0] * len(preds)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight],
                                device=gt[0].device)
    )

    total_loss = 0.0

    for idx, (pred, scale_w) in enumerate(zip(preds, scale_weights)):

        gt_scaled = gt[idx]
        # F.interpolate(
        #     gt.float(),
        #     size=pred.shape[-2:],
        #     mode="nearest"
        # )

        bce = criterion(pred, gt_scaled)
        dice = dice_loss(pred, gt_scaled)

        total_loss += scale_w * (
            bce_weight * bce +
            dice_weight * dice
        )

    return total_loss