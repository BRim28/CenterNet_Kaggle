"""
Combined Evidence prediction head.

This module combines the classification and instance prediction heads into a
single Detectron2-compatible module.

Input
-----
features:
    List[Tensor]
        [
            P3: (B, C, H3, W3),
            P4: (B, C, H4, W4),
            P5: (B, C, H5, W5),
            P6: (B, C, H6, W6),
            P7: (B, C, H7, W7),
        ]

Output
------
pred_cls_logits:
    List[(B,1,H,W)]

pred_inst:
    List[(B,1,H,W)]
"""

from __future__ import annotations

import torch
from typing import List

from torch import Tensor
from torch import nn

import os
import torchvision.utils as vutils

from .classification_head import EvidenceClassificationHead
from .instance_head import EvidenceInstanceHead
from .retrieval_head import EvidenceRetrievalHead
from ..evidence.evidence_target_generator import EvidenceTargetGenerator
from .losses import (
    ClassificationLossType,
    LossComputer,
)
from .fusion_head import build_fusion_head

#FIXME: Move this function to 
def aligned_bilinear(tensor, factor):
    assert tensor.dim() == 4
    assert factor >= 1
    assert int(factor) == factor

    if factor == 1:
        return tensor

    h, w = tensor.size()[2:]
    tensor = F.pad(tensor, pad=(0, 1, 0, 1), mode="replicate")
    oh = factor * h + 1
    ow = factor * w + 1
    tensor = F.interpolate(
        tensor, size=(oh, ow),
        mode='bilinear',
        align_corners=True
    )
    tensor = F.pad(
        tensor, pad=(factor // 2, 0, factor // 2, 0),
        mode="replicate"
    )

    return tensor[:, :, :oh - 1, :ow - 1]


def save_feature_maps(tensor_list, output_root):
    """
    Save grayscale feature maps from a list of tensors (BCHW).
    
    Args:
        tensor_list (list of torch.Tensor): Each tensor has shape [B, C, H, W].
        output_root (str): Path to the root folder where results will be saved.
    """
    os.makedirs(output_root, exist_ok=True)

    for scale_idx, feat in enumerate(tensor_list):
        # Create a folder for this scale
        scale_folder = os.path.join(output_root, f"scale_{scale_idx}")
        os.makedirs(scale_folder, exist_ok=True)

        # Iterate over batch
        for b in range(feat.size(0)):
            # Each channel is a feature map
            for c in range(feat.size(1)):
                fmap = feat[b, c, :, :].detach().cpu()

                # Normalize to [0,1] for saving
                fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-5)

                # Save as image
                filename = os.path.join(scale_folder, f"sample{b}_channel{c}.png")
                vutils.save_image(fmap.unsqueeze(0), filename)

class EvidenceHead(nn.Module):
    """
    Combined Evidence prediction head.

    This class is intentionally thin and simply orchestrates the
    classification and instance branches.
    """

    def __init__(
        self,
        *,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        prior_prob: float = 0.01,
        num_classes=1,
        strides=[8, 16, 32, 64, 128],
        classification_loss: ClassificationLossType = "focal",
        output_dir: str = None,
        instance_embedding_dim: int = 64,
        is_training: bool = True,
        loss_weights: dict[str, float] = None,
    ) -> None:
        super().__init__()
        self.training = is_training
        self.classification_head = EvidenceClassificationHead(
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_convs=num_convs,
            prior_prob=prior_prob,
            num_classes=num_classes,
        )

        self.instance_head = EvidenceInstanceHead(
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_convs=num_convs,
            instance_embedding_dim=instance_embedding_dim,
        )

        self.retrieval_head = EvidenceRetrievalHead(
            in_channels=feat_channels+instance_embedding_dim,
            feat_channels=feat_channels+instance_embedding_dim,
            num_convs=num_convs,
        )

        self.evidence_target_generator = EvidenceTargetGenerator(
            strides=strides,
            num_classes=num_classes,
        )

        self.context_fusion = build_fusion_head(num_outputs=128)
        self.class_fusion = build_fusion_head()
        self.instance_fusion = build_fusion_head()

        self.loss_computer = LossComputer(
            classification_loss=classification_loss,
            output_dir=output_dir,
            retrieval_scaling_factor=4,
            loss_weights=loss_weights,
            strides=strides,
        )
    def forward(
        self,
        images,
        gt_instances,
        features: List[Tensor],

    ):
        """
        Compute evidence predictions.

        Parameters
        ----------
        features:
            Multi-scale FPN features.

        Returns
        -------
        pred_cls_logits:
            List of classification logits.

        pred_inst:
            List of instance logits.
        """
        evidence_targets = None
        pred_instances = None
        retrieved_embeddings = None
        if gt_instances is not None:
            evidence_targets = self.evidence_target_generator(
                gt_instances,
                features,
            )

        pred_cls_logits, cls_embeddings = self.classification_head(features)
        pred_instances, pred_inst_embeddings = self.instance_head(features, gt_instances=evidence_targets.assignments, class_maps=pred_cls_logits if not self.training else None, is_training=self.training)

        # concatenated_features = [
        #         torch.cat(
        #         [
        #             cls_e,
        #             inst_e,
        #         ],
        #         dim=1,
        #     ) for cls_e, inst_e in zip(cls_features, pred_inst) #NOTE that here i am using predinst and not inst_features
        # ]

        # retrieved_embeddings = self.retrieval_head(concatenated_features)
        


        losses = {}
        proposals = None
        losses, proposals = self.loss_computer(
            pred_cls_logits,
            pred_instances,
            retrieved_embeddings,
            evidence_targets,
            images=images if not self.training else None,
            is_training=self.training,
        )

        return proposals, losses





__all__ = [
    "EvidenceHead",
]