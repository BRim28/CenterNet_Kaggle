'''
!!! It is the version that doesnt return the proposals. The updated is in losses_improved.py
The refinements refer to **replacing in-loop backprop Grad-CAM with forward Key-Query projections**, 
using **Key-Query projections with learnable temperature scaling**, and adding a **differentiable Soft-Argmax for box recovery**. 
These changes eliminate training bottlenecks and enable end-to-end optimization without post-processing heuristics.
'''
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

class EvidenceBasedInstanceLoss(nn.Module):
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
    ) -> Tensor:
        if len(metadata) == 0:
            return sum(p.sum() * 0.0 for p in predictions)

        # Step 1: Single-pass Key projection across all FPN feature maps
        projected_fpn = [self.key_proj(f_map) for f_map in predictions]

        total_bce = 0.0
        total_dice = 0.0
        total_giou = 0.0
        total_instances = len(metadata)

        # Step 2: Iterate level-by-level to ensure safe tensor operations
        for level_idx in range(len(predictions)):
            level_insts = metadata.by_level(level_idx)
            if not level_insts:
                continue

            _, C, H_l, W_l = predictions[level_idx].shape
            device = predictions[level_idx].device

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
                gt_boxes.append(inst.gt_box)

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

            # Step 4: Compute Losses
            # BCE & Dice losses
            bce = F.binary_cross_entropy_with_logits(sim_logits, batch_targets, reduction="sum")
            sim_probs = torch.sigmoid(sim_logits)
            dice = self.dice(sim_probs, batch_targets) * len(level_insts)

            # Differentiable Extrema GIoU loss
            pred_boxes = self.box_extractor(evidence_map)
            giou = (1.0 - F.mse_loss(pred_boxes, batch_gt_boxes, reduction="mean")) * len(level_insts)

            total_bce += bce
            total_dice += dice
            total_giou += giou

        # Normalize across all instances in the batch
        mean_bce = total_bce / total_instances
        mean_dice = total_dice / total_instances
        mean_giou = total_giou / total_instances

        return (self.bce_weight * mean_bce) + (self.dice_weight * mean_dice) + (self.giou_weight * mean_giou)