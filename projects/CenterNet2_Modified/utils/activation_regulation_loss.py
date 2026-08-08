
import torch.nn.functional as F
import torch
import math
import os
import numpy as np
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
        Y_hat = Y_hat - Y_hat.amin(dim=(2, 3), keepdim=True)
        Y_hat = Y_hat / Y_hat.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                        
    elif activation == "sigmoid":
        Y_hat = torch.sigmoid(Y_hat)
    elif activation == None:
        pass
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


def multiscale_bce_loss(
    preds,
    gt,
    pos_weight=1.0,
    scale_weights=None,
):
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight],device=gt[0].device))
    total_loss = 0.0
    for idx, pred in enumerate(preds):
        scale_w = scale_weights[idx] if scale_weights is not None else 1.0
        bce = criterion(pred, gt[idx])
        total_loss += scale_w * bce
    return total_loss


class instance_projection_module(nn.Module):
    def __init__(self, D):
        self.gate_mlp = nn.Sequential(
            nn.Linear(D, D),
            nn.ReLU(),
            nn.Linear(D, D)
        )

        self.dynamic_mlp = nn.Sequential(
            nn.Linear(D, D),
            nn.ReLU(),
            nn.Linear(D, D * D)
        )

        self.q_proj = nn.Linear(D, D)
        self.k_proj = nn.Linear(D, D)
        self.v_proj = nn.Linear(D, D)


def saliency_regulation_loss(target_maps, level_logits, level_features, images, gt_instances, threshold=1e-6, outpath=None, quantile=0.99, box_threshold=None, num_classes=None, iter_idx=None, projection_module=None, instance_projection_method="cross_attention"):
    device = level_logits[0].device
    total_falseNeg_loss = torch.tensor(0.0, device=device)
    total_containment_loss = torch.tensor(0.0, device=device)
    total_spread_loss = torch.tensor(0.0, device=device)
    # 1. Iterate over all images in the batch
    for image_idx, instances in enumerate(gt_instances):
        if instances is None or len(instances) == 0:
            continue
        boxes = instances.gt_boxes.tensor.to(device)
        class_labels = instances.gt_classes.to(device)
        proposal_levels = instances.proposal_levels.to(device)
        proposal_centers = instances.proposal_centers.to(device)   
        image_size = images.image_sizes[image_idx]
        img_h, img_w = image_size
        save_vis = (outpath is not None and iter_idx is not None and iter_idx % 100 == 0)
        if save_vis:
            img = images.tensor[image_idx, :3, :img_h, :img_w].detach().cpu()
            img = img.permute(1, 2, 0)
            img = (img - img.min()) / (img.max() - img.min() + 1e-6)
            vis_rows = []
        image_falseNeg_loss = torch.tensor(0.0, device=device)
        image_containment_loss = torch.tensor(0.0, device=device)
        image_spread_loss = torch.tensor(0.0, device=device)
        # 1. Iterate over all ground truth objects in the image
        for gt_object_id, (box, cls_label, proposal_lvl, proposal_ctr) in enumerate(zip(boxes, class_labels, proposal_levels, proposal_centers)):
            cls_label = int(cls_label.item())
            # generating the box mask for saliency loss calculation for individual object instace
            gt_map = torch.zeros((img_h, img_w), device=device, dtype=torch.float32)
            if cls_label < 0 or cls_label >= num_classes:
                    continue
            x0 = torch.clamp(torch.floor(box[0]).long(), 0, img_w - 1)
            y0 = torch.clamp(torch.floor(box[1]).long(), 0, img_h - 1)
            x1 = torch.clamp(torch.ceil(box[2]).long(), x0 + 1, img_w)
            y1 = torch.clamp(torch.ceil(box[3]).long(), y0 + 1, img_h)
            gt_map[y0:y1, x0:x1] = 1.0
            proposal_score = level_logits[proposal_lvl][image_idx, cls_label, proposal_ctr[1], proposal_ctr[0]]
            # gt_score = target_maps[proposal_lvl][image_idx, cls_label, proposal_ctr[1], proposal_ctr[0]]
            # print(f"GT Score: {gt_score.item():.4f}, Pred Score: {proposal_score.item():.4f}, Selected: {proposal_score.item() >= threshold}")
            
            #TODO: Try removing this loss during ablation to see if it improves performance
            if proposal_score.item() < threshold:
                image_falseNeg_loss += 1-proposal_score.item()
            






            
            # 3. Calculate the similarity wrt the proposal embedding and the feature maps at the proposal level
            # Simple Multiplication
            # embedding = level_features[image_idx, :, proposal_ctr[1], proposal_ctr[0]]
            # embedding = embedding.view(1, -1, 1, 1)
            # new_maps = level_features[image_idx:image_idx+1] * torch.embedding    # [1,C,H,W]
            # new_maps_projected = new_maps.sum(dim=1, keepdim=True) 

            # OR use cosine similarity
            instance_projection = projection_module[proposal_lvl]
            feature = level_features[proposal_lvl][image_idx]           # [D,H,W]
            feature.requires_grad_(True)
            D,H,W = feature.shape
            instance_embedding = feature[:, proposal_ctr[1], proposal_ctr[0]]
            feature_flat = feature.flatten(1).T           # [HW,D]

            if instance_projection_method == "channel_gate":
                gate = torch.sigmoid(instance_projection.gate_mlp(instance_embedding))   # [D]
                new_maps = feature * gate.view(D,1,1)
                new_maps_projected = new_maps.sum(0, keepdim=True).unsqueeze(0)

            if instance_projection_method == "dynamic_conv":
                weight = instance_projection.dynamic_mlp(instance_embedding)
                weight = weight.view(D, D)                  # output x input
                feature_flat = feature.view(D, -1)          # [D,HW]
                new_maps = (weight @ feature_flat).view(D,H,W)
                new_maps_projected = new_maps.sum(0, keepdim=True).unsqueeze(0)

            if instance_projection_method == "cross_attention":
                q = instance_projection.q_proj(instance_embedding).unsqueeze(0)    # [1,D]
                k = instance_projection.k_proj(feature_flat)                       # [HW,D]
                v = instance_projection.v_proj(feature_flat)                       # [HW,D]
                attn = torch.softmax(q @ k.T / math.sqrt(D), dim=-1)   # [1,HW]
                context = attn @ v                                 # [1,D]
                new_maps = feature * context.view(D,1,1)
                new_maps_projected = new_maps.sum(0, keepdim=True).unsqueeze(0)

            if instance_projection_method == "spatial_gate":
                feature_flat = feature.flatten(1).T                 # [HW,D]
                sim = F.cosine_similarity(feature_flat,instance_embedding.unsqueeze(0),dim=1).view(1, H, W)                                     # [1,H,W]
                gate = torch.sigmoid(5.0 * sim)                     # optional sharpening
                new_maps = feature * gate                           # broadcast -> [D,H,W]
                new_maps_projected = new_maps.sum(0, keepdim=True).unsqueeze(0)

            new_maps_projected = torch.sigmoid(new_maps_projected)
            instance_score = new_maps_projected[0,0,proposal_ctr[1],proposal_ctr[0]]
            
            grads = torch.autograd.grad(instance_score,new_maps,retain_graph=True)[0] # [D,H,W]
                        
            weights = grads.mean(dim=(1,2), keepdim=True)  # [D,1,1]

            raw_cam = (weights * new_maps).sum(dim=0, keepdim=True)   # [1,H,W]

            # cam = F.relu(cam)

            raw_cam = F.interpolate(
                raw_cam.unsqueeze(0),                          # [1,1,H,W]
                size=image_size,
                mode="bilinear",
                align_corners=False
            )[0,0]


            # weights = grads_i.mean(dim=(2, 3), keepdim=True)
            # raw_cam = (weights * feature_i).sum(dim=1, keepdim=True)
            # raw_cam = F.interpolate(raw_cam, size=image_size, mode="bilinear", align_corners=False)[0, 0]
            if save_vis and image_idx==0:
                cam = raw_cam.detach().cpu()
                cam = torch.relu(cam)
                cam = cam - cam.min()
                cam = cam / cam.max().clamp(min=1e-6)
                
                cam_sigmoid = torch.sigmoid(torch.relu(raw_cam)).detach().cpu()
                gt = gt_map.detach().cpu()
                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                # GT
                axes[0].imshow(img)
                axes[0].imshow(gt, alpha=0.45, cmap="Reds")
                axes[0].set_title("GT")
                # Raw CAM
                axes[1].imshow(img)
                axes[1].imshow(cam, alpha=0.45, cmap="jet")
                axes[1].set_title("CAM")
                # Sigmoid CAM
                axes[2].imshow(img)
                axes[2].imshow(cam_sigmoid, alpha=0.45, cmap="jet", vmin=0, vmax=1)
                axes[2].set_title("Sigmoid CAM")
                for ax in axes:
                    ax.axis("off")
                fig.canvas.draw()
                row = np.asarray(fig.canvas.buffer_rgba())[..., :3]
                plt.close(fig)
                vis_rows.append(row)
            # calculating the activation regulation loss between the generated saliency map and the ground truth box mask
            loss_containment = containment_loss(gt_map.unsqueeze(0).unsqueeze(0), raw_cam.unsqueeze(0).unsqueeze(0), activation="sigmoid", quantile=quantile, weight=1.0)
            loss_spread = spread_loss(gt_map.unsqueeze(0).unsqueeze(0), raw_cam.unsqueeze(0).unsqueeze(0), activation="sigmoid", quantile=quantile, weight=1.0)
            image_containment_loss += loss_containment
            image_spread_loss += loss_spread
        #FIXME: check if i should divide by the following or count the valid instances where they are not skipped using continue in the above loops
        image_falseNeg_loss /= len(boxes)
        image_containment_loss /= len(boxes)
        image_spread_loss /= len(boxes)
        total_falseNeg_loss += image_falseNeg_loss
        total_containment_loss += image_containment_loss
        total_spread_loss += image_spread_loss
        if save_vis and len(vis_rows):
            canvas = np.vstack(vis_rows)
            os.makedirs(outpath, exist_ok=True)
            plt.imsave(os.path.join(outpath, f"iter_{iter_idx:06d}.png"),canvas)
    total_falseNeg_loss /= len(gt_instances)
    total_containment_loss /= len(gt_instances)
    total_spread_loss /= len(gt_instances)
    return total_falseNeg_loss, total_containment_loss, total_spread_loss
