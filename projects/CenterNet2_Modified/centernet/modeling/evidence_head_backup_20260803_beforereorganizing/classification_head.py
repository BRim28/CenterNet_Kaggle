"""
Evidence classification prediction head.

Produces one classification logit map per FPN level with shape:

    (B, 1, H, W)

UPDATE
1. In the 1st Aug version, changed the projection kernel size to 1
"""

from __future__ import annotations

from typing import List
import torch
import torch.nn as nn
from torch import Tensor

from .layers import Scale, initialize_conv
from .towers import SharedTower


class EvidenceClassificationHead(nn.Module):
    """
    Evidence classification prediction head.

    A shared convolutional tower is applied to every FPN feature followed by
    a lightweight prediction layer.
    """

    def __init__(
        self,
        *,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        prior_prob: float = 0.01,
        num_classes=1,
    ) -> None:
        super().__init__()

        self.tower = SharedTower(
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_convs=num_convs,
        )

        self.predictor = nn.Conv2d(
            feat_channels,
            num_classes,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.scale = Scale(1.0)

        initialize_conv(self.predictor)

        bias = -torch.log(torch.tensor((1.0 - prior_prob) / prior_prob))
        nn.init.constant_(self.predictor.bias, float(bias))

    def forward(
        self,
        features: List[Tensor],
    ) -> List[Tensor]:
        tower_features = self.tower(features)

        outputs: List[Tensor] = []

        for feature in tower_features:
            outputs.append(
                self.scale(
                    self.predictor(feature)
                )
            )

        return outputs, tower_features


__all__ = [
    "EvidenceClassificationHead",
]