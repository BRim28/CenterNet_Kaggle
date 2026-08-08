"""
Reusable neural network layers for the Evidence prediction head.

This module provides lightweight building blocks shared by all evidence heads.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
from torch import Tensor


class Scale(nn.Module):
    """
    Learnable scalar multiplier.

    Similar to FCOS but generalized for arbitrary prediction branches.
    """

    def __init__(self, init_value: float = 1.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init_value)))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


class ConvNormAct(nn.Sequential):
    """
    Conv -> GroupNorm -> ReLU block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 32,
        bias: bool = False,
    ) -> None:
        if padding is None:
            padding = kernel_size // 2

        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=bias,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )


class ConvTower(nn.Module):
    """
    Stack of ConvNormAct layers.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        channels: int,
        num_convs: int,
        groups: int = 32,
    ) -> None:
        super().__init__()

        layers = []

        current_channels = in_channels

        for _ in range(num_convs):
            layers.append(
                ConvNormAct(
                    current_channels,
                    channels,
                    groups=groups,
                )
            )
            current_channels = channels

        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


def initialize_conv(module: nn.Module) -> None:
    """
    Initialize convolutional layers using Detectron2/FCOS convention.
    """
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, std=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

        elif isinstance(m, nn.GroupNorm):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def make_prediction_head(
    *,
    in_channels: int,
    feat_channels: int,
    num_convs: int,
    out_channels: int,
) -> nn.Sequential:
    """
    Construct a complete prediction head.
    """
    tower = ConvTower(
        in_channels=in_channels,
        channels=feat_channels,
        num_convs=num_convs,
    )

    predictor = nn.Conv2d(
        feat_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
    )

    head = nn.Sequential(
        tower,
        predictor,
    )

    initialize_conv(head)

    return head


__all__ = [
    "Scale",
    "ConvNormAct",
    "ConvTower",
    "initialize_conv",
    "make_prediction_head",
]