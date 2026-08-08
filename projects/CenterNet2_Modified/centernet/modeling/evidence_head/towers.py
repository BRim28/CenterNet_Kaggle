"""
Tower definitions for the Evidence prediction head.

This module provides reusable feature towers shared by the classification and
instance prediction branches.
"""

from __future__ import annotations

from typing import List

import torch.nn as nn
from torch import Tensor

from .layers import ConvTower, initialize_conv


class SharedTower(nn.Module):
    """
    Shared feature tower applied independently to every FPN level.
    """

    def __init__(
        self,
        *,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()

        self.tower = ConvTower(
            in_channels=in_channels,
            channels=feat_channels,
            num_convs=num_convs,
            groups=norm_groups,
        )

        initialize_conv(self)

    def forward(
        self,
        features: List[Tensor],
    ) -> List[Tensor]:
        return [self.tower(feature) for feature in features]


class TwinTower(nn.Module):
    """
    Independent towers for classification and instance branches.
    """

    def __init__(
        self,
        *,
        in_channels: int = 256,
        feat_channels: int = 256,
        num_convs: int = 4,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()

        self.cls_tower = ConvTower(
            in_channels=in_channels,
            channels=feat_channels,
            num_convs=num_convs,
            groups=norm_groups,
        )

        self.inst_tower = ConvTower(
            in_channels=in_channels,
            channels=feat_channels,
            num_convs=num_convs,
            groups=norm_groups,
        )

        initialize_conv(self)

    def forward(
        self,
        features: List[Tensor],
    ) -> tuple[List[Tensor], List[Tensor]]:
        cls_features = [
            self.cls_tower(feature)
            for feature in features
        ]

        inst_features = [
            self.inst_tower(feature)
            for feature in features
        ]

        return cls_features, inst_features


__all__ = [
    "SharedTower",
    "TwinTower",
]