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
pred_cls:
    List[(B,1,H,W)]

pred_inst:
    List[(B,1,H,W)]
"""

from __future__ import annotations

import torch
from typing import List

from torch import Tensor
from torch import nn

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
    ) -> None:
        super().__init__()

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
        )

        self.retrieval_head = EvidenceRetrievalHead(
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_convs=num_convs,
        )

        self.evidence_target_generator = EvidenceTargetGenerator(
            strides=strides,
        )

        self.context_fusion = build_fusion_head(num_outputs=128)
        self.class_fusion = build_fusion_head()
        self.instance_fusion = build_fusion_head()

        self.loss_computer = LossComputer(
            classification_loss=classification_loss,
            output_dir=output_dir,
            retrieval_scaling_factor=4,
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
        pred_cls:
            List of classification logits.

        pred_inst:
            List of instance logits.
        """
        pred_cls, cls_features = self.classification_head(features)
        pred_inst, inst_features = self.instance_head(features)
        
        #FIXME: Currently using fused features
        target_size = tuple(x * 2 for x in features[0].size()[2:])
        context_features = self.context_fusion(features, target_size=target_size)
        cls_features = self.class_fusion(cls_features, target_size=target_size)
        inst_features = self.instance_fusion(inst_features, target_size=target_size)

        concatenated_features = torch.cat(
            [
                context_features,
                cls_features,
                inst_features,
            ],
            dim=1,
        )
        retrieved_embeddings = self.retrieval_head([concatenated_features])
        
        evidence_targets = self.evidence_target_generator(
            gt_instances,
            pred_cls,
        )


        losses, proposals = self.loss_computer(
            pred_cls,
            pred_inst,
            retrieved_embeddings,
            evidence_targets,
        )

        return proposals, losses


__all__ = [
    "EvidenceHead",
]