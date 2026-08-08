"""
Loss functions for Evidence-based Instance Learning.

This module implements binary cross-entropy, sigmoid focal loss, Dice loss,
and a thin orchestrator for computing classification and instance losses.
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

from collections import defaultdict
import matplotlib.pyplot as plt
from .fusion_head import aligned_bilinear

ClassificationLossType = Literal["bce", "focal"]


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
        self.inst_target_generator = InstanceTargetGenerator()

        self.similarity_fn = CosineSimilarityWithTemperature(init_tau=init_tau)

        # Projections shared across all FPN feature levels
        self.query_proj = nn.Linear(in_channels, in_channels)
        self.key_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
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

        # Step 1: Project key maps once per list level
        # Efficient 1x1 conv across each level tensor in the list
        projected_fpn = [self.key_proj(f_map) for f_map in predictions]

        # Step 2: Group instances by their FPN level index (integer 0, 1, 2, ...)
        level_groups = defaultdict(list)
        for inst in instances:
            level_groups[inst.level].append(inst)

        total_bce = 0.0
        total_dice = 0.0
        total_instances = len(instances)

        # Step 3: Process each FPN level index independently in vectorized batches
        for level_idx, level_insts in level_groups.items():
            key_maps = []
            raw_queries = []
            targets = []

            for inst in level_insts:
                b_idx = inst.image_index
                y, x = inst.feature_y, inst.feature_x

                # Access pre-projected key map by integer list index
                k_map = projected_fpn[level_idx][b_idx]  # Shape: (C, H_lvl, W_lvl)
                q_vec = k_map[:, y, x]                   # Shape: (C,)
                
                # Target generated at this specific level's spatial resolution
                target = self.inst_target_generator(k_map, inst) # Shape: (1, H_lvl, W_lvl)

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

            # Accumulate loss sums
            bce = F.binary_cross_entropy_with_logits(sim_logits, batch_targets, reduction="sum")
            sim_probs = torch.sigmoid(sim_logits)

            dice = self.dice(sim_probs, batch_targets) * len(level_insts)

            total_bce += bce
            total_dice += dice



            # # =====================================================================
            # # Debug Visualization: Plot & Save 1st Instance GT vs Pred
            # # =====================================================================
            # if len(level_insts) > 0 and current_step%50==0:
            #     # Extract the 1st instance's GT target and predicted probability map
            #     gt_map_1st = batch_targets[0, 0].detach().cpu().numpy()     # Shape: (H_lvl, W_lvl)
            #     pred_map_1st = sim_probs[0, 0].detach().cpu().numpy()       # Shape: (H_lvl, W_lvl)
            #     # pred_map_1st = torch.sigmoid(sim_probs[0, 0]).detach().cpu().numpy()       # Shape: (H_lvl, W_lvl)

            #     fig, axes = plt.subplots(1, 2, figsize=(10, 5))

            #     # Ground Truth Plot
            #     im_gt = axes[0].imshow(gt_map_1st, cmap="gray", vmin=0.0, vmax=1.0)
            #     axes[0].set_title("Ground Truth Target (1st Instance)")
            #     axes[0].axis("off")
            #     fig.colorbar(im_gt, ax=axes[0], fraction=0.046, pad=0.04)

            #     # Prediction Plot
            #     im_pred = axes[1].imshow(pred_map_1st, cmap="gray", vmin=0.0, vmax=1.0)
            #     axes[1].set_title("Predicted Similarity Map (1st Instance)")
            #     axes[1].axis("off")
            #     fig.colorbar(im_pred, ax=axes[1], fraction=0.046, pad=0.04)

            #     plt.tight_layout()
            #     os.makedirs(f"{self.output_dir}/DEBUG/InstHead/", exist_ok=True)
            #     filename = f"{self.output_dir}/DEBUG/InstHead/pred_gt_step_{current_step:05d}_L{level_idx}.png"
            #     plt.savefig(filename, dpi=150, bbox_inches="tight")
            #     plt.close(fig)
            # # =====================================================================
            # =====================================================================
            # Debug Visualization: Plot ALL instances grouped by image_id
            # =====================================================================
            if len(level_insts) > 0 and current_step % 50 == 0:
                
                # Group batch indices by image_index
                image_groups = defaultdict(list)
                for batch_idx, inst in enumerate(level_insts):
                    image_groups[inst.image_index].append(batch_idx)

                os.makedirs(f"{self.output_dir}/DEBUG/InstHead/", exist_ok=True)

                for image_idx, batch_indices in image_groups.items():
                    num_instances = len(batch_indices)

                    fig, axes = plt.subplots(
                        num_instances, 2,
                        figsize=(10, 5 * num_instances),
                        squeeze=False
                    )

                    for row, batch_idx in enumerate(batch_indices):
                        gt_map = batch_targets[batch_idx, 0].detach().cpu().numpy()
                        pred_map = sim_probs[batch_idx, 0].detach().cpu().numpy()

                        # Ground Truth
                        im_gt = axes[row, 0].imshow(gt_map, cmap="gray", vmin=0.0, vmax=1.0)
                        axes[row, 0].set_title(f"GT | Img {image_idx} | Inst {row}")
                        axes[row, 0].axis("off")
                        fig.colorbar(im_gt, ax=axes[row, 0], fraction=0.046, pad=0.04)

                        # Prediction
                        im_pred = axes[row, 1].imshow(pred_map, cmap="gray", vmin=0.0, vmax=1.0)
                        axes[row, 1].set_title(f"Pred | Img {image_idx} | Inst {row}")
                        axes[row, 1].axis("off")
                        fig.colorbar(im_pred, ax=axes[row, 1], fraction=0.046, pad=0.04)

                    plt.tight_layout()

                    filename = (
                        f"{self.output_dir}/DEBUG/InstHead/"
                        f"step_{current_step:05d}_L{level_idx}_Img{image_idx}.png"
                    )
                    plt.savefig(filename, dpi=150, bbox_inches="tight")
                    plt.close(fig)
                    break
            # =====================================================================










        # Step 4: Average total loss across all instances
        mean_bce = total_bce / total_instances
        mean_dice = total_dice / total_instances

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
    ) -> None:
        super().__init__()

        self.cls_loss = ClassificationLoss(classification_loss)
        self.inst_loss = InstanceLoss(output_dir=output_dir)
        self.retrieval_loss = RetrievalLoss(retrieval_scaling_factor=retrieval_scaling_factor, output_dir=output_dir)
        self.register_buffer("loss_compute_step", torch.tensor(0, dtype=torch.long), persistent=False)
        self.output_dir = output_dir

    def forward(
        self,
        pred_cls: List[Tensor],
        pred_inst: List[Tensor],
        retrieved_embeddings: Tensor,
        targets: EvidenceTargets,
    ) -> LossOutputs:

        self.loss_compute_step += 1
        current_step = self.loss_compute_step.item()

        if len(pred_cls) != len(targets.classification.tensors):
            raise ValueError("Classification prediction/target mismatch.")

        # if len(pred_inst) != len(targets.instance.tensors):
        #     raise ValueError("Instance prediction/target mismatch.")

        cls_loss = pred_cls[0].new_zeros(())
        inst_loss = pred_cls[0].new_zeros(())
        retrieval_loss = pred_cls[0].new_zeros(())


        if current_step%50==0:
            # level_index = 4
            # C = pred_cls[level_index][0].shape[0]
            # fig, ax = plt.subplots(C, 3, figsize=(6, 2*C), squeeze=False)
            # for c in range(C):
            #     ax[c,0].imshow(torch.sigmoid(pred_cls[level_index][0][c]).detach().cpu(), cmap="gray", vmin=0.0, vmax=1.0); ax[c,0].set_title(f"Sig(Pred_{c})"); ax[c,0].axis("off")
            #     ax[c,1].imshow(pred_cls[level_index][0][c].detach().cpu(), cmap="gray"); ax[c,1].set_title(f"Pred_{c}"); ax[c,1].axis("off")
            #     ax[c,2].imshow(targets.classification.tensors[level_index][0][c].detach().cpu(), cmap="gray", vmin=0.0, vmax=1.0); ax[c,2].set_title(f"GT_{c}"); ax[c,2].axis("off")
            # plt.tight_layout()
            # os.makedirs(f"{self.output_dir}/DEBUG/ClsHead/", exist_ok=True)
            # filename = f"{self.output_dir}/DEBUG/ClsHead/clshead_step_{current_step:05d}.png"
            # plt.savefig(filename, dpi=200); plt.close()
            num_levels = len(pred_cls)
            C = min(pred_cls[0].shape[1],2)  # assuming same number of classes at every level
            fig, ax = plt.subplots(C * num_levels, 3,figsize=(6, 2 * C * num_levels),squeeze=False)
            for level_index in range(num_levels):
                for c in range(C):
                    row = level_index * C + c
                    # Ground truth
                    ax[row, 0].imshow(targets.classification.tensors[level_index][0, c].detach().cpu(),cmap="gray", vmin=0.0, vmax=1.0)
                    ax[row, 0].set_title(f"L{level_index} GT_{c}")
                    ax[row, 0].axis("off")
                    # Raw logits
                    ax[row, 1].imshow(pred_cls[level_index][0, c].detach().cpu(),cmap="gray", vmin=0.0, vmax=1.0)
                    ax[row, 1].set_title(f"L{level_index} Pred_{c}")
                    ax[row, 1].axis("off")
                    # Sigmoid prediction
                    ax[row, 2].imshow(torch.sigmoid(pred_cls[level_index][0, c]).detach().cpu(),cmap="gray", vmin=0.0, vmax=1.0)
                    ax[row, 2].set_title(f"L{level_index} Sig(Pred_{c})")
                    ax[row, 2].axis("off")
            plt.tight_layout()
            os.makedirs(f"{self.output_dir}/DEBUG/ClsHead/", exist_ok=True)
            filename = f"{self.output_dir}/DEBUG/ClsHead/clshead_step_{current_step:05d}.png"
            plt.savefig(filename, dpi=200)
            plt.close()



        for prediction, target in zip(
            pred_cls,
            targets.classification.tensors,
        ):
            cls_loss = cls_loss + self.cls_loss(
                prediction,
                target,
            )

        inst_loss = inst_loss + self.inst_loss(
            pred_inst,
            targets.assignments,
        )

        retrieval_loss = retrieval_loss + self.retrieval_loss(
            retrieved_embeddings,
            targets.assignments,
        )

        num_levels = float(len(pred_cls))

        return LossOutputs(
            loss_cls=cls_loss / num_levels,
            loss_inst=inst_loss / num_levels,
            loss_retrieval=retrieval_loss / num_levels,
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