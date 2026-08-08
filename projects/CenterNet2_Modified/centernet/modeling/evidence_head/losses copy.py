"""
Loss functions for Evidence-based Instance Learning.

This module implements binary cross-entropy, sigmoid focal loss, Dice loss,
and a thin orchestrator for computing classification and instance losses.

Updates:
1. In the 1st Aug update, Focal loss is normalized using positive pixel count rather than all pixels
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Any
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..evidence.structures import EvidenceTargets
from ..evidence.instance_targets import InstanceTargetGenerator
from ..evidence.retrieval_targets import RetrievalTargetGenerator
from .utils import aligned_bilinear

from collections import defaultdict
import matplotlib.pyplot as plt
from .fusion_head import aligned_bilinear

from detectron2.structures import Boxes, Instances
# from detectron2.layers import aligned_bilinear
from scipy import ndimage
from typing import Optional
import matplotlib.patches as patches

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, List
from scipy.ndimage import label

ClassificationLossType = Literal["bce", "focal"]


def masks_to_boxes(mask):
    lbl, n = ndimage.label(mask)
    if n == 0: return []

    boxes = []
    for i in range(1, n + 1):
        ys, xs = torch.where(torch.from_numpy(lbl == i))
        if len(xs) == 0: continue
        boxes.append(torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=torch.float32))
    return boxes


def target_map_to_box(
    target: torch.Tensor,
    stride: float,
    threshold: float = 1e-6,
    center: Optional[torch.Tensor] = None,
    debug: bool = False,
    debug_tag: str = "target_map",
    debug_dir: str = "output/CenterNet2/DEBUG/maps2box",
) -> List[torch.Tensor]:
    """
    Returns a list of boxes — one per connected component in the
    thresholded map. `center`, if given, is only applied when there's
    a single component (ambiguous otherwise which component it belongs to).
    """
    if target.ndim > 2:
        target = target.squeeze()
        if target.ndim != 2:
            raise ValueError(f"Expected target to squeeze to 2D, got shape {target.shape}")
    device, dtype = target.device, target.dtype

    binary = (target > threshold).cpu().numpy()
    if not binary.any():
        return []

    labeled, num_components = label(binary)

    boxes = []
    for comp_id in range(1, num_components + 1):
        comp_mask = labeled == comp_id
        ys, xs = np.nonzero(comp_mask)
        x0c, x1c = int(xs.min()), int(xs.max())
        y0c, y1c = int(ys.min()), int(ys.max())

        # zero out other components so edge-fraction math only sees this one
        comp_target = target.clone()
        comp_target[~torch.from_numpy(comp_mask).to(device)] = 0.0
        sub = comp_target[y0c:y1c + 1, x0c:x1c + 1]

        use_center = center if num_components == 1 else None

        if x0c == x1c and y0c == y1c:
            v = max(min(float(sub[0, 0]), 1.0), 0.0)
            area = v * stride * stride
            if use_center is not None:
                cx, cy = float(use_center[0]), float(use_center[1])
                cell_x0 = x0c * stride
                w = 2 * min(cx - cell_x0, cell_x0 + stride - cx)
                h = area / w if w > threshold else 0.0
                x0, x1 = cx - w / 2, cx + w / 2
                y0, y1 = cy - h / 2, cy + h / 2
            else:
                w = h = v * stride
                x0 = x0c * stride + 0.5 * (stride - w); x1 = x0 + w
                y0 = y0c * stride + 0.5 * (stride - h); y1 = y0 + h
            boxes.append(torch.tensor([x0, y0, x1, y1], device=device, dtype=dtype))
            continue

        row_max, best_row = sub.max(dim=1)[0].max(0)
        row = sub[best_row]
        y_frac = max(float(row_max), threshold)
        left_frac, right_frac = float(row[0]) / y_frac, float(row[-1]) / y_frac
        x0 = x0c * stride + stride * (1.0 - left_frac)
        x1 = x1c * stride + stride * right_frac

        col_max, best_col = sub.max(dim=0)[0].max(0)
        col = sub[:, best_col]
        x_frac = max(float(col_max), threshold)
        top_frac, bottom_frac = float(col[0]) / x_frac, float(col[-1]) / x_frac
        y0 = y0c * stride + stride * (1.0 - top_frac)
        y1 = y1c * stride + stride * bottom_frac

        if use_center is not None:
            cx, cy = float(use_center[0]), float(use_center[1])
            w, h = x1 - x0, y1 - y0
            x0, x1 = cx - w / 2, cx + w / 2
            y0, y1 = cy - h / 2, cy + h / 2

        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        boxes.append(torch.tensor([x0, y0, x1, y1], device=device, dtype=dtype))

    if debug:
        _debug_plot(target, stride, boxes, debug_tag, debug_dir)

    return boxes


def _debug_plot(target, stride, boxes, tag, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    h, w = target.shape
    fig, ax = plt.subplots(1)
    ax.imshow(target.detach().cpu().numpy(), extent=[0, w * stride, h * stride, 0], cmap="viridis")
    for i, box in enumerate(boxes):
        x0, y0, x1, y1 = box.detach().cpu().tolist()
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=2))
        ax.text(x0, y0 - 2, str(i), color="red", fontsize=8)
    ax.set_title(f"{tag} | {len(boxes)} box(es)")
    fig.savefig(os.path.join(out_dir, f"{tag}.png"))
    plt.close(fig)

# def _debug_plot(target, stride, box, tag, out_dir):
#     os.makedirs(out_dir, exist_ok=True)
#     h, w = target.shape
#     fig, ax = plt.subplots(1)
#     ax.imshow(target.detach().cpu().numpy(), extent=[0, w * stride, h * stride, 0], cmap="gray")
#     x0, y0, x1, y1 = box.detach().cpu().tolist()
#     ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red", linewidth=1))
#     ax.set_title(f"{tag} | box=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f})")
#     fig.savefig(os.path.join(out_dir, f"{tag}.png"))
#     plt.close(fig)

# def target_map_to_box(
#     target: torch.Tensor,
#     stride: float,
#     threshold: float = 1e-6,
#     center: Optional[torch.Tensor] = None,  # (cx, cy) in image coords, if known
# ) -> Optional[torch.Tensor]:
#     if target.ndim == 3:
#         target = target[0]
#     elif target.ndim == 4:
#         target = target[0, 0]
#     device, dtype = target.device, target.dtype

#     ys, xs = torch.nonzero(target > threshold, as_tuple=True)
#     if xs.numel() == 0:
#         return None

#     x0c, x1c = int(xs.min()), int(xs.max())
#     y0c, y1c = int(ys.min()), int(ys.max())
#     sub = target[y0c:y1c + 1, x0c:x1c + 1]

#     # --- single-cell box: center resolves width/height split exactly ---
#     if x0c == x1c and y0c == y1c:
#         v = max(min(float(sub[0, 0]), 1.0), 0.0)
#         area = v * stride * stride
#         if center is not None:
#             cx, cy = float(center[0]), float(center[1])
#             cell_x0, cell_y0 = x0c * stride, y0c * stride
#             # distance from center to each cell edge caps w/h on that side
#             w = 2 * min(cx - cell_x0, cell_x0 + stride - cx)
#             h = area / w if w > threshold else 0.0
#             x0, x1 = cx - w / 2, cx + w / 2
#             y0, y1 = cy - h / 2, cy + h / 2
#         else:
#             w = h = v * stride  # fallback: arbitrary equal split
#             x0 = x0c * stride + 0.5 * (stride - w); x1 = x0 + w
#             y0 = y0c * stride + 0.5 * (stride - h); y1 = y0 + h
#         return torch.tensor([x0, y0, x1, y1], device=device, dtype=dtype)

#     # --- multi-cell: same as before, then optionally blend with center ---
#     row_max, best_row = sub.max(dim=1)[0].max(0)
#     row = sub[best_row]
#     y_frac = max(float(row_max), threshold)
#     left_frac, right_frac = float(row[0]) / y_frac, float(row[-1]) / y_frac
#     x0 = x0c * stride + stride * (1.0 - left_frac)
#     x1 = x1c * stride + stride * right_frac

#     col_max, best_col = sub.max(dim=0)[0].max(0)
#     col = sub[:, best_col]
#     x_frac = max(float(col_max), threshold)
#     top_frac, bottom_frac = float(col[0]) / x_frac, float(col[-1]) / x_frac
#     y0 = y0c * stride + stride * (1.0 - top_frac)
#     y1 = y1c * stride + stride * bottom_frac

#     if center is not None:
#         # enforce consistency: recentre box on predicted center, keep width/height
#         cx, cy = float(center[0]), float(center[1])
#         w, h = x1 - x0, y1 - y0
#         x0, x1 = cx - w / 2, cx + w / 2
#         y0, y1 = cy - h / 2, cy + h / 2

#     x0, x1 = sorted((x0, x1))
#     y0, y1 = sorted((y0, y1))

#     box = torch.tensor([x0, y0, x1, y1], device=device, dtype=dtype)
#     debug = True
#     if debug:
#         _debug_plot(target, stride, box, "maps2box", "output/CenterNet2/DEBUG/maps2box")

#     return box


# def preds_to_instances(preds, pred_cls, images, strides, mask_thresh=0.5):
#     H, W = images.tensor.shape[-2:]
#     outputs = [[] for _ in range(len(images.image_sizes))]

#     for p in preds:
#         sim = torch.sigmoid(p["similarity_map"][None])
#         sim = aligned_bilinear(sim, strides[p["level"]])[0, 0, :H, :W]
#         boxes = masks_to_boxes((sim > mask_thresh).cpu().numpy())

#         for box in boxes:
#             inst = Instances((H, W))
#             inst.pred_boxes = Boxes(box[None])
#             inst.scores = torch.sigmoid(pred_cls[p["level"]][p["image_index"], p["class_id"], p["feature_y"], p["feature_x"]])[None]
#             inst.pred_classes = torch.tensor([p["class_id"]], device=box.device)
#             inst.pred_masks = (sim > mask_thresh)[None]
#             #FIXME: Using temporary fix
#             inst.objectness_logits = pred_cls[p["level"]][p["image_index"], p["class_id"], p["feature_y"], p["feature_x"]][None] 
#             outputs[p["image_index"]].append(inst)

#     results = []
#     for img_id, lst in enumerate(outputs):
#         if not lst:
#             r = Instances((H, W))
#             device = pred_cls[0].device

#             r.pred_boxes = Boxes(torch.empty((0, 4), device=device))
#             r.scores = torch.empty((0,), device=device)
#             r.pred_classes = torch.empty((0,), dtype=torch.long, device=device)
#             r.objectness_logits = torch.empty((0,), device=device)
#             # r.pred_masks = torch.empty((0, 1, H, W), dtype=torch.bool, device=device)

#             results.append(r)
#             continue

#         r = Instances((H, W))
#         r.pred_boxes = Boxes.cat([x.pred_boxes for x in lst])
#         r.scores = torch.cat([x.scores for x in lst])
#         r.pred_classes = torch.cat([x.pred_classes for x in lst])
#         r.objectness_logits = torch.cat([x.objectness_logits for x in lst])
#         # r.pred_masks = torch.stack([x.pred_masks.squeeze(0) for x in lst], dim=0)[:, None]
#         results.append(r)

#     return results

def preds_to_instances(
    preds,
    pred_cls,
    images,
    strides,
    mask_thresh=0.5,
    box_decode_method: str = "cca",  # "cca" or "analytic"
    center_from_feature: bool = False,  # only used by "analytic": use feature_x/y*stride as center
):
    H, W = images.tensor.shape[-2:]
    outputs = [[] for _ in range(len(images.image_sizes))]

    for p in preds:
        sim = torch.sigmoid(p["similarity_map"][None])
        stride = strides[p["level"]]
        sim = aligned_bilinear(sim, stride)[0, 0, :H, :W]
        mask = sim > mask_thresh

        if box_decode_method == "cca":
            boxes = masks_to_boxes(mask.cpu().numpy())  # may yield multiple boxes (components)
        # elif box_decode_method == "analytic":
        #     center = None
        #     if center_from_feature:
        #         center = torch.tensor(
        #             [p["feature_x"] * stride, p["feature_y"] * stride],
        #             device=sim.device,
        #         )
        #     box = target_map_to_box(mask.float()[None], stride=stride, center=center)
        #     boxes = box[None].cpu().numpy() if box is not None else []
        # elif box_decode_method == "analytic":
        #     raw_sim = torch.sigmoid(p["similarity_map"])  # strided size, e.g. 100x100
        #     raw_mask = (raw_sim > mask_thresh).float()[None]
        #     center = None
        #     if center_from_feature:
        #         center = torch.tensor([p["feature_x"] * stride, p["feature_y"] * stride], device=raw_sim.device)
        #     box = target_map_to_box(raw_mask, stride=stride, center=center)
        #     boxes = box[None].cpu().numpy() if box is not None else []
        elif box_decode_method == "analytic":
            raw_sim = torch.sigmoid(p["similarity_map"]).squeeze()
            raw_mask = (raw_sim > mask_thresh).float()[None]
            center = None
            if center_from_feature:
                center = torch.tensor([p["feature_x"] * stride, p["feature_y"] * stride], device=raw_sim.device)
            box_list = target_map_to_box(raw_mask, stride=stride, center=center, debug=True)  # returns List[Tensor]
            boxes = [b.cpu().numpy() for b in box_list]
        else:
            raise ValueError(f"Unknown box_decode_method: {box_decode_method}")

        for box in boxes:
            inst = Instances((H, W))
            inst.pred_boxes = Boxes(box[None])
            inst.scores = torch.sigmoid(pred_cls[p["level"]][p["image_index"], p["class_id"], p["feature_y"], p["feature_x"]])[None]
            inst.pred_classes = torch.tensor([p["class_id"]], device=box.device)
            inst.pred_masks = mask[None]
            #FIXME: Using temporary fix
            inst.objectness_logits = pred_cls[p["level"]][p["image_index"], p["class_id"], p["feature_y"], p["feature_x"]][None]
            outputs[p["image_index"]].append(inst)

    results = []
    for img_id, lst in enumerate(outputs):
        if not lst:
            r = Instances((H, W))
            device = pred_cls[0].device
            r.pred_boxes = Boxes(torch.empty((0, 4), device=device))
            r.scores = torch.empty((0,), device=device)
            r.pred_classes = torch.empty((0,), dtype=torch.long, device=device)
            r.objectness_logits = torch.empty((0,), device=device)
            results.append(r)
            continue

        r = Instances((H, W))
        r.pred_boxes = Boxes.cat([x.pred_boxes for x in lst])
        r.scores = torch.cat([x.scores for x in lst])
        r.pred_classes = torch.cat([x.pred_classes for x in lst])
        r.objectness_logits = torch.cat([x.objectness_logits for x in lst])
        results.append(r)

    return results

def visualize_predictions(pred_inst, pred_cls, output_dir, current_step):
    save_dir = os.path.join(output_dir, "DEBUG", "Inference")
    os.makedirs(save_dir, exist_ok=True)

    batch_size = pred_cls[0].shape[0]
    num_levels, num_classes = len(pred_cls), pred_cls[0].shape[1]

    for image_index in range(batch_size):

        # ---------- Instance similarity maps ----------
        preds = [p for p in pred_inst if p["image_index"] == image_index]

        if len(preds):
            fig, axes = plt.subplots(len(preds), 1, figsize=(3.2, 2.2 * len(preds)), squeeze=False)

            for row, pred_i in enumerate(preds):
                pred_map = torch.sigmoid(pred_i["similarity_map"][0]).detach().cpu().numpy()
                x, y = pred_i["feature_x"], pred_i["feature_y"]
                cls_score = torch.sigmoid(pred_cls[pred_i["level"]][image_index, pred_i["class_id"], y, x]).item()

                ax = axes[row, 0]
                ax.imshow(pred_map, cmap="viridis", vmin=0, vmax=1)
                ax.scatter(x, y, marker="x", c="red", s=5, linewidths=1)
                ax.text(0.98,0.98,f"L{pred_i['level']} C{pred_i['class_id']} {cls_score:.3f}",transform=ax.transAxes,ha="right",va="top",color="red",fontsize=8,bbox=dict(facecolor="white",alpha=0.7,edgecolor="none"))
                ax.axis("off")

            plt.subplots_adjust(left=0.02,right=0.98,top=0.98,bottom=0.02,hspace=0.05)
            plt.savefig(os.path.join(save_dir,f"Inst_Step_{current_step:05d}_img_{image_index}.png"),dpi=200,bbox_inches="tight",pad_inches=0.02)
            plt.close(fig)

        # ---------- Classification maps ----------
        fig, axes = plt.subplots(num_levels, num_classes, figsize=(2.2 * num_classes, 2.2 * num_levels), squeeze=False)

        for level in range(num_levels):
            for cls in range(num_classes):
                pred_map = torch.sigmoid(pred_cls[level][image_index, cls]).detach().cpu().numpy()
                ax = axes[level, cls]
                if cls == 0: ax.set_ylabel(f"P{level}", fontsize=10)
                if level == 0: ax.set_title(f"C{cls}")
                ax.imshow(pred_map, cmap="viridis", vmin=0, vmax=1)
                ax.axis("off")

        plt.subplots_adjust(left=0.01,right=0.99,top=0.95,bottom=0.01,wspace=0.02)
        plt.savefig(os.path.join(save_dir,f"Cls_Step_{current_step:05d}_img_{image_index}.png"),dpi=200,bbox_inches="tight",pad_inches=0.02)
        plt.close(fig)


def visualize_instance_similarity(
    pred_inst,
    pred_cls,
    target_inst,
    target_cls,
    output_dir,
    current_step,
    image_index=0,
):
    """
    Visualize GT and predicted similarity maps for all instances belonging
    to a given image.

    Args:
        pred_inst: List of predicted instances.
        pred_cls: List of classification feature maps (one per FPN level).
        target_inst: targets.instance_similarity
        output_dir: Output directory.
        current_step: Current training iteration.
        image_index: Image to visualize.
    """
    pairs = [(pred_i, gt_i) for pred_i, gt_i in zip(pred_inst, target_inst) if pred_i["image_index"] == image_index]
    if len(pairs) == 0:
        return
    n = len(pairs)
    fig, axes = plt.subplots(nrows=n,ncols=2,figsize=(4.5, 2.2 * n),squeeze=False)
    for row, (pred_i, gt_i) in enumerate(pairs):
        gt_map = gt_i["similarity_map"][0].detach().cpu().numpy()
        pred_map = torch.sigmoid(pred_i["similarity_map"][0]).detach().cpu().numpy()
        x = pred_i["feature_x"]
        y = pred_i["feature_y"]
        cls_score = torch.sigmoid(pred_cls[pred_i["level"]][pred_i["image_index"],pred_i["class_id"],y,x,]).item()
        # ---------------- GT ----------------
        ax = axes[row, 0]
        ax.imshow(gt_map, cmap="gray", vmin=0, vmax=1)
        ax.scatter(x, y, marker="x", c="red", s=5, linewidths=1)
        if row == 0:
            ax.set_title("GT", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        # ---------------- Prediction ----------------
        ax = axes[row, 1]
        ax.imshow(pred_map, cmap="viridis", vmin=0, vmax=1)
        ax.scatter(x, y, marker="x", c="red", s=5, linewidths=1)
        if row == 0:
            ax.set_title("Prediction", fontsize=10)
        ax.text(0.98,0.98,f"L{pred_i['level']}_{cls_score:.3f}", transform=ax.transAxes, ha="right", va="top", color="red", fontsize=8, bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
        ax.set_xticks([])
        ax.set_yticks([])
    plt.subplots_adjust(left=0.02,right=0.98,top=0.97,bottom=0.02,wspace=0.02,hspace=0.05)
    save_dir = os.path.join(output_dir, "DEBUG", "InstHead")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir,f"Step_{current_step:05d}_img_{image_index}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ---------- Plot cls maps for image_index ----------
    num_levels = len(pred_cls)
    num_classes = min(10, pred_cls[0].shape[1])
    fig, axes = plt.subplots(num_levels, num_classes * 2,figsize=(2.2 * num_classes * 2, 2.2 * num_levels),squeeze=False)
    for level in range(num_levels):
        for cls in range(num_classes):
            gt_map = target_cls[level][image_index, cls].detach().cpu().numpy()
            pred_map = torch.sigmoid(pred_cls[level][image_index, cls]).detach().cpu().numpy()
            ax = axes[level, 2 * cls]
            if cls == 0:
                ax.set_ylabel(f"P{level}", fontsize=10)
            ax.imshow(gt_map, cmap="gray", vmin=0, vmax=1)
            if level == 0:
                ax.set_title(f"GT C{cls}")
            ax.axis("off")
            ax = axes[level, 2 * cls + 1]
            ax.imshow(pred_map, cmap="viridis", vmin=0, vmax=1)
            if level == 0:
                ax.set_title(f"Pred C{cls}")
            ax.axis("off")
    plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, wspace=0.02)

    save_dir = os.path.join(output_dir, "DEBUG", "ClsHead")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir,f"Step_{current_step:05d}_img_{image_index}_cls.png",),dpi=200,bbox_inches="tight",pad_inches=0.02)
    plt.close(fig)



@dataclass()
class LossOutputs:
    """
    Container holding computed losses.
    """

    loss_cls: Tensor
    loss_inst: Tensor
    loss_retrieval: Tensor

    def as_dict(self) -> dict[str, Tensor]:
        return {
            "loss_cls": self.loss_cls,
            "loss_inst": self.loss_inst,
            "loss_retrieval": self.loss_retrieval,
        }


class DiceLoss(nn.Module):
    """
    Soft Dice loss.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        prediction = prediction.sigmoid()

        prediction = prediction.flatten(1)
        target = target.flatten(1)

        intersection = (prediction * target).sum(dim=1)
        denominator = prediction.sum(dim=1) + target.sum(dim=1)

        dice = (2.0 * intersection + self.eps) / (
            denominator + self.eps
        )

        return (1.0 - dice).mean()


class SigmoidFocalLoss(nn.Module):
    """
    Standard sigmoid focal loss.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        bce = F.binary_cross_entropy_with_logits(
            prediction,
            target,
            reduction="none",
        )

        prob = torch.sigmoid(prediction)
        pt = torch.where(target > 0.5, prob, 1.0 - prob)

        alpha = torch.where(
            target > 0.5,
            self.alpha,
            1.0 - self.alpha,
        )

        loss = alpha * ((1.0 - pt) ** self.gamma) * bce


        '''Using normalization wrt postive samples rather than all pixels.'''
        # return loss.mean()
        loss = loss.sum() / target.sum().clamp(min=1)
        return loss


class ClassificationLoss(nn.Module):
    """
    Configurable classification loss.
    """

    def __init__(
        self,
        loss_type: ClassificationLossType = "focal",
    ) -> None:
        super().__init__()

        if loss_type == "focal":
            self.loss: nn.Module = SigmoidFocalLoss(alpha=0.30)
        elif loss_type == "bce":
            self.loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0)
)
        else:
            raise ValueError(f"Unknown classification loss: {loss_type}")

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        return self.loss(prediction, target)

class CosineSimilarityWithTemperature(nn.Module):
    """Computes cosine similarity scaled by a learnable temperature (tau)."""
    def __init__(self, init_tau: float = 0.07) -> None:
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(torch.log(torch.tensor(init_tau))))

    def forward(self, query_vectors: Tensor, key_maps: Tensor) -> Tensor:
        # L2-normalize queries (N, C) and key maps (N, C, H, W)
        query_norm = F.normalize(query_vectors, p=2, dim=1)
        key_norm = F.normalize(key_maps, p=2, dim=1)

        # Batch cosine similarity
        cosine_sim = torch.einsum("nc, nchw -> nhw", query_norm, key_norm).unsqueeze(1)

        # Scale by temperature
        tau = torch.exp(self.log_tau).clamp(min=1e-4)
        return cosine_sim / tau


class InstanceLoss(nn.Module):
    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        in_channels: int = 64,
        init_tau: float = 0.07,
        output_dir: str = None,
    ) -> None:
        super().__init__()

        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
        self.register_buffer("forward_step", torch.tensor(0, dtype=torch.long), persistent=False)
        self.output_dir = output_dir

    def forward(
        self,
        predictions: List[Tensor],  # List of FPN feature tensors, e.g. [Tensor(B, C, H0, W0), Tensor(B, C, H1, W1), ...]
        instances: List[Any],       # List of ground truth instances (where inst.level is an integer index: 0, 1, 2, ...)
    ) -> Tensor:
        # Increment global forward step counter
        self.forward_step += 1
        current_step = self.forward_step.item()

        if not instances:
            return sum(p.sum() * 0.0 for p in predictions)
        total_bce = 0.0
        total_dice = 0.0

        for pred_inst, gt_inst in zip(predictions, instances):

            gt_sim_map = gt_inst['similarity_map']
            pred_sim_logits = pred_inst['similarity_map']
            pred_sim_probs = torch.sigmoid(pred_sim_logits)

            bce = F.binary_cross_entropy_with_logits(pred_sim_logits, gt_sim_map, reduction="sum")
            dice = self.dice(pred_sim_probs, gt_sim_map)

            total_bce += bce
            total_dice += dice

        # Step 4: Average total loss across all instances
        mean_bce = total_bce / len(predictions)
        mean_dice = total_dice / len(predictions)

        return (self.bce_weight * mean_bce) + (self.dice_weight * mean_dice)


class RetrievalLoss(nn.Module):
    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 0.0,
        in_channels: int = 64,
        init_tau: float = 0.07,
        retrieval_scaling_factor: int = 4,
        output_dir: str = None,
    ) -> None:
        super().__init__()

        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss()
        self.retrieval_target_generator = RetrievalTargetGenerator()

        self.similarity_fn = CosineSimilarityWithTemperature(init_tau=init_tau)

        # Projections shared across all FPN feature levels
        self.query_proj = nn.Linear(in_channels, in_channels)
        self.key_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.register_buffer("forward_step", torch.tensor(0, dtype=torch.long), persistent=False)
        self.output_dir = output_dir
        self.retrieval_scaling_factor = retrieval_scaling_factor
    
    def forward(
        self,
        predictions: List[Tensor],  # List of FPN feature tensors, e.g. [Tensor(B, C, H0, W0), Tensor(B, C, H1, W1), ...]
        instances: List[Any],       # List of ground truth instances (where inst.level is an integer index: 0, 1, 2, ...)
    ) -> Tensor:
        # Increment global forward step counter
        self.forward_step += 1
        current_step = self.forward_step.item()

        if not instances:
            return sum(p.sum() * 0.0 for p in predictions)

        # Step 1: Project key maps once per list level
        # Efficient 1x1 conv across each level tensor in the list
        projected_fpn = [self.key_proj(f_map) for f_map in predictions]

        # # Step 2: Group instances by their FPN level index (integer 0, 1, 2, ...)
        # level_groups = defaultdict(list)
        # for inst in instances:
        #     level_groups[inst.level].append(inst)

        total_bce = 0.0
        total_dice = 0.0
        total_instances = len(instances)

        # Step 3: Process each FPN level index independently in vectorized batches
        # for level_idx, level_insts in level_groups.items():
        key_maps = []
        raw_queries = []
        targets = []
        boxes = []

        for inst in instances:
            b_idx = inst.image_index
            
            x, y = inst.center
            boxes.append(inst.box)
        
            if self.retrieval_scaling_factor != 1.0:
                x = torch.round(x / self.retrieval_scaling_factor).int()
                y = torch.round(y / self.retrieval_scaling_factor).int()
            
            # Access pre-projected key map by integer list index
            k_map = projected_fpn[0][b_idx]  # Shape: (C, H_lvl, W_lvl)
            q_vec = k_map[:, y, x]                   # Shape: (C,)
            
            # Target generated at this specific level's spatial resolution
            target = self.retrieval_target_generator(input_shape = k_map[0,:,:].shape, dtype=k_map[0].dtype, device=k_map[0].device, instance=inst, retrieval_scaling_factor=self.retrieval_scaling_factor) # Shape: (1, H_lvl, W_lvl)

            key_maps.append(k_map)
            raw_queries.append(q_vec)
            targets.append(target)

        # Stack tensors—safe because all items inside this level share identical (C, H_lvl, W_lvl)
        batch_key_maps = torch.stack(key_maps, dim=0)       # (N_lvl, C, H_lvl, W_lvl)
        batch_raw_queries = torch.stack(raw_queries, dim=0) # (N_lvl, C)
        batch_targets = torch.cat(targets, dim=0)           # (N_lvl, 1, H_lvl, W_lvl)

        # Query linear transformation
        batch_queries = self.query_proj(batch_raw_queries)

        # Compute similarity logits for this level group
        sim_logits = self.similarity_fn(batch_queries, batch_key_maps)  # (N_lvl, 1, H_lvl, W_lvl)
        sim_logits = aligned_bilinear(sim_logits,self.retrieval_scaling_factor)

        # Accumulate loss sums
        bce = F.binary_cross_entropy_with_logits(sim_logits, batch_targets, reduction="sum")
        
        sim_probs = torch.sigmoid(sim_logits)




        # =====================================================================
        # Debug Visualization: Plot & Save 1st 3 Instances GT vs Pred vs Logits
        # =====================================================================
        if len(instances) > 0 and current_step % 50 == 0:
            num_to_plot = min(3, len(batch_targets))  # plot up to 3 instances
            fig, axes = plt.subplots(num_to_plot, 3, figsize=(15, 5 * num_to_plot))

            for i in range(num_to_plot):
                gt_map = batch_targets[i, 0].detach().cpu().numpy()
                pred_map = sim_probs[i, 0].detach().cpu().numpy()
                logit_map = sim_logits[i, 0].detach().cpu().numpy()

                # Known bounding box coordinates
                x0, y0, x1, y1 = boxes[i].detach().cpu().numpy().tolist()  # adjust if stored differently

                # --- Ground Truth ---
                im_gt = axes[i, 0].imshow(gt_map, cmap="gray", vmin=0.0, vmax=1.0)
                axes[i, 0].set_title(f"GT Target (Inst {i+1})")
                axes[i, 0].axis("off")
                fig.colorbar(im_gt, ax=axes[i, 0], fraction=0.046, pad=0.04)
                rect_gt = plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                        linewidth=2, edgecolor="green", facecolor="none")
                axes[i, 0].add_patch(rect_gt)

                # --- Prediction ---
                im_pred = axes[i, 1].imshow(pred_map, cmap="gray", vmin=0.0, vmax=1.0)
                axes[i, 1].set_title(f"Predicted Map (Inst {i+1})")
                axes[i, 1].axis("off")
                fig.colorbar(im_pred, ax=axes[i, 1], fraction=0.046, pad=0.04)
                rect_pred = plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                        linewidth=2, edgecolor="green", facecolor="none")
                axes[i, 1].add_patch(rect_pred)

                # --- Logits ---
                im_logit = axes[i, 2].imshow(logit_map, cmap="gray")
                axes[i, 2].set_title(f"Logits Map (Inst {i+1})")
                axes[i, 2].axis("off")
                fig.colorbar(im_logit, ax=axes[i, 2], fraction=0.046, pad=0.04)
                rect_logit = plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                        linewidth=2, edgecolor="green", facecolor="none")
                axes[i, 2].add_patch(rect_logit)

            plt.tight_layout()
            os.makedirs(f"{self.output_dir}/DEBUG/RetrievalHead/", exist_ok=True)
            filename = f"{self.output_dir}/DEBUG/RetrievalHead/pred_gt_logits_step_{current_step:05d}.png"
            plt.savefig(filename, dpi=150, bbox_inches="tight")
            plt.close(fig)
        # =====================================================================









        #FIXME: the below scaling is unnecessary
        dice = self.dice(sim_probs, batch_targets) * len(instances)

        total_bce += bce
        total_dice += dice




        # Step 4: Average total loss across all instances
        mean_bce = total_bce / total_instances
        mean_dice = total_dice / total_instances

        return (self.bce_weight * mean_bce) + (self.dice_weight * mean_dice)



class LossComputer(nn.Module):
    """
    Compute package losses across all FPN levels.
    """

    def __init__(
        self,
        classification_loss: ClassificationLossType = "focal",
        output_dir: str = None,
        retrieval_scaling_factor:int=4,
        is_training: bool = True,
        loss_weights: dict[str, float] = None,
        strides: List[int] = [8, 16, 32, 64, 128],
    ) -> None:
        super().__init__()

        self.cls_loss = ClassificationLoss(classification_loss)
        self.inst_loss = InstanceLoss(output_dir=output_dir)
        self.retrieval_loss = RetrievalLoss(retrieval_scaling_factor=retrieval_scaling_factor, output_dir=output_dir)
        self.register_buffer("loss_compute_step", torch.tensor(0, dtype=torch.long), persistent=False)
        self.output_dir = output_dir
        self.training = is_training
        self.loss_weights = loss_weights
        self.strides = strides

    def forward(
        self,
        pred_cls: List[Tensor]=None,
        pred_inst: List[Tensor]=None,
        retrieved_embeddings: Tensor=None,
        targets: EvidenceTargets=None,
        images: Tensor=None,
    ) -> LossOutputs:
        # Inference Path
        self.loss_compute_step += 1
        current_step = self.loss_compute_step.item()
        
        if targets is None and images is not None: 
            visualize_predictions(pred_inst,pred_cls, self.output_dir, current_step=current_step)
            return {},preds_to_instances(pred_inst, pred_cls, images, self.strides)

        
        if len(pred_cls) != len(targets.classification.tensors):
            raise ValueError("Classification prediction/target mismatch.")

        if len(pred_inst) != len(targets.instance_similarity):
            raise ValueError("Instance prediction/target mismatch.")

        cls_loss = pred_cls[0].new_zeros(())
        inst_loss = pred_cls[0].new_zeros(())
        retrieval_loss = pred_cls[0].new_zeros(())

        for prediction, target in zip(
            pred_cls,
            targets.classification.tensors,
        ):
            cls_loss = cls_loss + self.cls_loss(
                prediction,
                target,
            )
        if pred_inst is not None:
            inst_loss = self.inst_loss(
                pred_inst,
                targets.instance_similarity,
            )
        if retrieved_embeddings != None:
            retrieval_loss = self.retrieval_loss(
                retrieved_embeddings,
                targets.assignments,
            )

        num_levels = float(len(pred_cls))


        if current_step%50==0 and self.training:
            try:
                visualize_instance_similarity(pred_inst,pred_cls,targets.instance_similarity, targets.classification.tensors, self.output_dir,current_step,image_index=0)
            except:
                pass

        return LossOutputs(
            loss_cls=cls_loss  / num_levels, # normalize bcz we calculate loss for each level and then sum them up.
            loss_inst=inst_loss,
            loss_retrieval=retrieval_loss,
        ).as_dict(), None


__all__ = [
    "ClassificationLossType",
    "LossOutputs",
    "DiceLoss",
    "SigmoidFocalLoss",
    "ClassificationLoss",
    "InstanceLoss",
    "LossComputer",
]
