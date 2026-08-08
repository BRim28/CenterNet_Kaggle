"""
Evidence instance prediction head.

Produces one instance evidence logit map per FPN level with shape:

    (B, 1, H, W)
"""

from __future__ import annotations

from typing import List

import torch.nn as nn
from torch import Tensor

from .layers import Scale, initialize_conv
from .towers import SharedTower


class EvidenceInstanceHead(nn.Module):
    """
    Evidence instance prediction head.

    A shared convolutional tower is applied independently to every FPN level,
    followed by a single-channel prediction layer.
    """

    def __init__(
        self,
        *,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        instance_embedding_dim: int = 64,
    ) -> None:
        super().__init__()

        self.tower = SharedTower(
            in_channels=in_channels,
            feat_channels=feat_channels,
            num_convs=num_convs,
        )

        self.predictor = nn.Conv2d(
            feat_channels,
            instance_embedding_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        self.scale = Scale(1.0)

        initialize_conv(self.predictor)

    def forward(
        self,
        features: List[Tensor],
    ) -> List[Tensor]:
        """
        Compute instance evidence logits for all FPN levels.

        Parameters
        ----------
        features:
            List of FPN feature maps.

        Returns
        -------
        List[Tensor]
            Per-level instance logits, each with shape (B, 1, H, W).
        """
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
    "EvidenceInstanceHead",
]