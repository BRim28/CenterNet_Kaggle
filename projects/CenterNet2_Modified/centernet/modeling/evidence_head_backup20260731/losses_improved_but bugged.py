"""
But this is still bugged. Not sure what exactly it does in instloss. We'll update this later.
Loss functions for Evidence-based Instance Learning.

This module implements binary cross-entropy, sigmoid focal loss, Dice loss,
and a thin orchestrator for computing classification and instance losses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..evidence.structures import EvidenceTargets
from ..evidence.instance_targets import InstanceTargetGenerator

from collections import defaultdict

from detectron2.structures import Boxes, Instances

ClassificationLossType = Literal["bce", "focal"]


@dataclass()
class LossOutputs:
    """
    Container holding computed losses.
    """

    loss_cls: Tensor
    loss_inst: Tensor

    def as_dict(self) -> dict[str, Tensor]:
        return {
            "loss_cls": self.loss_cls,
            "loss_inst": self.loss_inst,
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

        return loss.mean()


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
            self.loss: nn.Module = SigmoidFocalLoss()
        elif loss_type == "bce":
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unknown classification loss: {loss_type}")

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        return self.loss(prediction, target)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Iterator


# =====================================================================
# 1. Assignment Metadata & Structures
# =====================================================================

@dataclass
class CanonicalAssignment:
    level: int           # FPN level index (0, 1, 2, ...)
    image_index: int     # Batch image index
    feature_y: int       # Anchor grid y coordinate
    feature_x: int       # Anchor grid x coordinate
    gt_box: Tensor       # Ground truth box tensor: [x1, y1, x2, y2] normalized in [0, 1]


@dataclass
class AssignmentMetadata:
    assignments: List[CanonicalAssignment] = field(default_factory=list)

    def by_level(self, level: int) -> List[CanonicalAssignment]:
        return [a for a in self.assignments if a.level == level]

    def __iter__(self) -> Iterator[CanonicalAssignment]:
        return iter(self.assignments)

    def __len__(self) -> int:
        return len(self.assignments)


# =====================================================================
# 2. Auxiliary Modules: Cosine Similarity & Soft-Argmax Box Extractor
# =====================================================================

class CosineSimilarityWithTemperature(nn.Module):
    """Computes L2-normalized cosine similarity scaled by learnable tau."""
    def __init__(self, init_tau: float = 0.07) -> None:
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(torch.log(torch.tensor(init_tau))))

    def forward(self, query_vectors: Tensor, key_maps: Tensor) -> Tensor:
        # L2-normalize vectors along channel dimension
        query_norm = F.normalize(query_vectors, p=2, dim=1)        # Shape: (N, C)
        key_norm = F.normalize(key_maps, p=2, dim=1)              # Shape: (N, C, H, W)

        # Batch dot-product
        cosine_sim = torch.einsum("nc, nchw -> nhw", query_norm, key_norm).unsqueeze(1)

        # Learnable temperature scaling
        tau = torch.exp(self.log_tau).clamp(min=1e-4)
        return cosine_sim / tau


class DifferentiableBoxExtractor(nn.Module):
    """Extracts bounding box extrema [x1, y1, x2, y2] directly from activation maps."""
    def forward(self, activation_map: Tensor) -> Tensor:
        # activation_map shape: (N, 1, H, W)
        N, _, H, W = activation_map.shape
        probs = F.softmax(activation_map.view(N, -1), dim=-1).view(N, 1, H, W)

        # Spatial coordinate grids normalized to [0, 1]
        grid_y = torch.linspace(0, 1, H, device=activation_map.device).view(1, 1, H, 1)
        grid_x = torch.linspace(0, 1, W, device=activation_map.device).view(1, 1, 1, W)

        # Expected centroid
        center_y = torch.sum(probs * grid_y, dim=(2, 3))  # Shape: (N, 1)
        center_x = torch.sum(probs * grid_x, dim=(2, 3))  # Shape: (N, 1)

        # Expected spatial variance to estimate spread (extent)
        var_y = torch.sqrt(torch.sum(probs * (grid_y - center_y.view(N, 1, 1, 1)) ** 2, dim=(2, 3)) + 1e-6)
        var_x = torch.sqrt(torch.sum(probs * (grid_x - center_x.view(N, 1, 1, 1)) ** 2, dim=(2, 3)) + 1e-6)

        x1 = torch.clamp(center_x - 1.96 * var_x, 0.0, 1.0)
        y1 = torch.clamp(center_y - 1.96 * var_y, 0.0, 1.0)
        x2 = torch.clamp(center_x + 1.96 * var_x, 0.0, 1.0)
        y2 = torch.clamp(center_y + 1.96 * var_y, 0.0, 1.0)

        return torch.cat([x1, y1, x2, y2], dim=1)  # Shape: (N, 4)


class SoftDiceLoss(nn.Module):
    """Soft Dice Loss for spatial activation maps."""
    def forward(self, pred: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * intersection + eps) / (union + eps)
        return (1.0 - dice).mean()


# =====================================================================
# 3. Complete Evidence-Based Instance Loss Engine
# =====================================================================

class InstanceLoss(nn.Module):
    def __init__(
        self,
        in_channels: int = 64,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        giou_weight: float = 2.0,
        init_tau: float = 0.07,
    ) -> None:
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.giou_weight = giou_weight

        self.dice = SoftDiceLoss()
        self.similarity_fn = CosineSimilarityWithTemperature(init_tau=init_tau)
        self.box_extractor = DifferentiableBoxExtractor()

        # Key and Query projection heads
        self.key_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.query_proj = nn.Linear(in_channels, in_channels)

        # Lightweight evidence fusion block
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, kernel_size=1)
        )

    def _generate_gaussian_target(self, inst: CanonicalAssignment, H: int, W: int, device: torch.device) -> Tensor:
        """Generates a 2D Gaussian mask target centered at feature coordinates."""
        y_grid = torch.arange(H, device=device).unsqueeze(1).repeat(1, W)
        x_grid = torch.arange(W, device=device).unsqueeze(0).repeat(H, 1)

        sigma = min(H, W) * 0.1
        dist = ((x_grid - inst.feature_x) ** 2 + (y_grid - inst.feature_y) ** 2) / (2 * sigma ** 2)
        target = torch.exp(-dist).unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, H, W)
        return target

    def forward(
            self,
            predictions: List[Tensor],         # List of FPN levels: [Tensor(B, C, H_l, W_l), ...]
            metadata: AssignmentMetadata,      # Object assignments
            image_sizes: List[Tuple[int, int]], # List of (image_height, image_width) per image in batch
        ) -> Tuple[Tensor, List[Instances]]:
        batch_size = len(image_sizes)
        device = predictions[0].device

        # Handle zero instances in batch safely
        if len(metadata) == 0:
            dummy_loss = sum(p.sum() * 0.0 for p in predictions)
            empty_proposals = [
                Instances(
                    image_size=img_size,
                    proposal_boxes=Boxes(torch.empty((0, 4), device=device)),
                    objectness_logits=torch.empty((0,), device=device),
                )
                for img_size in image_sizes
            ]
            return dummy_loss, empty_proposals

        # Step 1: Single-pass Key projection across all FPN feature maps
        projected_fpn = [self.key_proj(f_map) for f_map in predictions]

        total_bce = 0.0
        total_dice = 0.0
        total_giou = 0.0
        total_instances = len(metadata)

        # Containers to collect predictions mapped per image in the batch
        all_pred_boxes_per_img = [[] for _ in range(batch_size)]
        all_scores_per_img = [[] for _ in range(batch_size)]

        # Step 2: Iterate level-by-level to ensure safe tensor operations
        for level_idx in range(len(predictions)):
            level_insts = metadata.by_level(level_idx)
            if not level_insts:
                continue

            _, C, H_l, W_l = predictions[level_idx].shape

            key_maps = []
            raw_queries = []
            targets = []
            gt_boxes = []

            for inst in level_insts:
                b_idx = inst.image_index
                
                # Single-pass key reference
                k_map = projected_fpn[level_idx][b_idx]
                q_vec = k_map[:, inst.feature_y, inst.feature_x]
                
                target = self._generate_gaussian_target(inst, H_l, W_l, device)

                key_maps.append(k_map)
                raw_queries.append(q_vec)
                targets.append(target)
                gt_boxes.append(inst.box)

            # Stack level-specific tensors safely
            batch_key_maps = torch.stack(key_maps, dim=0)          # (N_l, C, H_l, W_l)
            batch_raw_queries = torch.stack(raw_queries, dim=0)    # (N_l, C)
            batch_targets = torch.cat(targets, dim=0)              # (N_l, 1, H_l, W_l)
            batch_gt_boxes = torch.stack(gt_boxes, dim=0)          # (N_l, 4)

            # Query transformation
            batch_queries = self.query_proj(batch_raw_queries)     # (N_l, C)

            # Temperature-scaled cosine similarity logits
            sim_logits = self.similarity_fn(batch_queries, batch_key_maps)  # (N_l, 1, H_l, W_l)

            # Step 3: Multi-Aspect Evidence Fusion
            fusion_input = torch.cat([batch_key_maps, sim_logits], dim=1)    # (N_l, C+1, H_l, W_l)
            evidence_map = self.fusion_conv(fusion_input)                    # (N_l, 1, H_l, W_l)

            # # Step 4: Compute Losses
            # bce = F.binary_cross_entropy_with_logits(sim_logits, batch_targets, reduction="sum")
            # sim_probs = torch.sigmoid(sim_logits)
            # dice = self.dice(sim_probs, batch_targets) * len(level_insts)

            # # Extract normalized boxes [x1, y1, x2, y2] in [0, 1] range
            # pred_norm_boxes = self.box_extractor(evidence_map)
            # giou = (1.0 - F.mse_loss(pred_norm_boxes, batch_gt_boxes, reduction="mean")) * len(level_insts)

            # total_bce += bce
            # total_dice += dice
            # total_giou += giou

            # Step 4: Compute Losses
            # BCE loss (sum over level group)
            bce = F.binary_cross_entropy_with_logits(sim_logits, batch_targets, reduction="sum")
            
            # Dice loss (bounded in [0, 1], multiplied by num level insts)
            sim_probs = torch.sigmoid(sim_logits)
            dice = self.dice(sim_probs, batch_targets) * len(level_insts)

            # Box loss using Smooth L1 Loss (strictly >= 0)
            pred_norm_boxes = self.box_extractor(evidence_map)
            box_loss = F.smooth_l1_loss(pred_norm_boxes, batch_gt_boxes, reduction="sum")

            total_bce += bce
            total_dice += dice
            total_giou += box_loss

            # Step 5: Process predicted boxes for Detectron2 Instances
            # Objectness scores derived from peak activation energy
            scores = sim_probs.flatten(1).max(dim=1)[0]

            for idx, inst in enumerate(level_insts):
                img_idx = inst.image_index
                img_h, img_w = image_sizes[img_idx]

                # Denormalize boxes from [0, 1] to absolute pixel dimensions (img_w, img_h)
                box_normalized = pred_norm_boxes[idx]
                box_abs = box_normalized * torch.tensor(
                    [img_w, img_h, img_w, img_h], device=device
                )

                all_pred_boxes_per_img[img_idx].append(box_abs)
                all_scores_per_img[img_idx].append(scores[idx])

        # Step 6: Construct Detectron2 Instances objects for each image in the batch
        proposals_per_image: List[Instances] = []
        for img_idx in range(batch_size):
            img_h, img_w = image_sizes[img_idx]
            inst_obj = Instances(image_size=(img_h, img_w))

            if len(all_pred_boxes_per_img[img_idx]) > 0:
                boxes_tensor = torch.stack(all_pred_boxes_per_img[img_idx], dim=0)
                scores_tensor = torch.stack(all_scores_per_img[img_idx], dim=0)

                inst_obj.proposal_boxes = Boxes(boxes_tensor)
                inst_obj.objectness_logits = scores_tensor
            else:
                inst_obj.proposal_boxes = Boxes(torch.empty((0, 4), device=device))
                inst_obj.objectness_logits = torch.empty((0,), device=device)

            proposals_per_image.append(inst_obj)

        # Normalize total loss across all instances
        mean_bce = total_bce / total_instances
        mean_dice = total_dice / total_instances
        mean_giou = total_giou / total_instances

        total_loss = (self.bce_weight * mean_bce) + (self.dice_weight * mean_dice) + (self.giou_weight * mean_giou)

        return total_loss, proposals_per_image

class LossComputer(nn.Module):
    """
    Compute package losses across all FPN levels.
    """

    def __init__(
        self,
        classification_loss: ClassificationLossType = "focal",
    ) -> None:
        super().__init__()

        self.cls_loss = ClassificationLoss(classification_loss)
        self.inst_loss = InstanceLoss()

    def forward(
        self,
        pred_cls: List[Tensor],
        pred_inst: List[Tensor],
        targets: EvidenceTargets,
        image_sizes,
    ) -> LossOutputs:
        if len(pred_cls) != len(targets.classification.tensors):
            raise ValueError("Classification prediction/target mismatch.")

        # if len(pred_inst) != len(targets.instance.tensors):
        #     raise ValueError("Instance prediction/target mismatch.")

        cls_loss = pred_cls[0].new_zeros(())
        inst_loss = pred_cls[0].new_zeros(())

        for prediction, target in zip(
            pred_cls,
            targets.classification.tensors,
        ):
            cls_loss = cls_loss + self.cls_loss(
                prediction,
                target,
            )

        # for prediction, target in zip(
        #     pred_inst,
        #     targets.assignments,
        # ):
        inst_loss, proposals = self.inst_loss(
            pred_inst,
            targets.assignments,
            image_sizes,
        )

        num_levels = float(len(pred_cls))

        return LossOutputs(
            loss_cls=cls_loss / num_levels,
            loss_inst=inst_loss / num_levels,
        ).as_dict(), proposals


__all__ = [
    "ClassificationLossType",
    "LossOutputs",
    "DiceLoss",
    "SigmoidFocalLoss",
    "ClassificationLoss",
    "InstanceLoss",
    "LossComputer",
]