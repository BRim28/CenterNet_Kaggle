"""
Utility functions for the Evidence-based Instance Learning package.

This module provides geometry helpers, coordinate transforms, overlap
computation, deterministic spiral search generation, clipping utilities,
and FPN-level helpers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import torch
from torch import Tensor


def assign_level_from_min_side(width: float, height: float, FPN_STRIDES = [8, 16, 32, 64, 128]) -> int:
    min_side = min(width, height)

    valid = [s for s in FPN_STRIDES if s < min_side]

    if valid:
        stride = max(valid)
    else:
        stride = FPN_STRIDES[0]  # smallest level for tiny objects

    return FPN_STRIDES.index(stride)

def assign_fpn_level(
    width: float,
    height: float,
    canonical_scale: float = 224.0,
    canonical_level: int = 4,
    min_level: int = 0,
    max_level: int = 4,
) -> int:
    """
    Assign a ground-truth box to a single FPN level using its minimum side.

    Parameters
    ----------
    width:
        Box width in pixels.
    height:
        Box height in pixels.
    canonical_scale:
        Canonical scale from the FPN paper.
    canonical_level:
        Canonical pyramid level (P4).
    """
    size = max(min(width, height), 1.0)
    level = canonical_level + torch.log2(torch.tensor(size / canonical_scale)).item()
    level = int(round(level)) - 3  # convert P3-P7 -> 0-4
    return max(min_level, min(level, max_level))


def box_width_height(box: Tensor) -> tuple[Tensor, Tensor]:
    """Return width and height for an XYXY box."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    return w, h


def box_center(box: Tensor) -> Tensor:
    """Return box center (x, y)."""
    return torch.stack(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5))


def image_to_feature_coords(
    point_xy: Tensor,
    stride: int,
) -> tuple[int, int]:
    """
    Convert image coordinates to integer feature coordinates.
    """
    x = int(torch.floor(point_xy[0] / stride).item())
    y = int(torch.floor(point_xy[1] / stride).item())
    return y, x


def feature_cell_box(
    y: int,
    x: int,
    stride: int,
    device: torch.device | None = None,
) -> Tensor:
    """
    Return the image-space box corresponding to a feature cell.
    """
    return torch.tensor(
        [
            x * stride,
            y * stride,
            (x + 1) * stride,
            (y + 1) * stride,
        ],
        dtype=torch.float32,
        device=device,
    )


def clip_feature_coords(
    y: int,
    x: int,
    height: int,
    width: int,
) -> tuple[int, int]:
    """Clip feature coordinates to valid bounds."""
    return (
        max(0, min(y, height - 1)),
        max(0, min(x, width - 1)),
    )


def intersection_area(box1: Tensor, box2: Tensor) -> Tensor:
    """Compute intersection area of two XYXY boxes."""
    x1 = torch.maximum(box1[0], box2[0])
    y1 = torch.maximum(box1[1], box2[1])
    x2 = torch.minimum(box1[2], box2[2])
    y2 = torch.minimum(box1[3], box2[3])

    w = torch.clamp(x2 - x1, min=0.0)
    h = torch.clamp(y2 - y1, min=0.0)
    return w * h


def overlap_fraction(
    gt_box: Tensor,
    cell_box: Tensor,
) -> Tensor:
    """
    Compute intersection(cell, box) / cell_area.
    """
    inter = intersection_area(gt_box, cell_box)
    area = (cell_box[2] - cell_box[0]) * (cell_box[3] - cell_box[1])
    return inter / torch.clamp(area, min=1e-6)


@lru_cache(maxsize=256)
def spiral_offsets(radius: int) -> tuple[tuple[int, int], ...]:
    """
    Generate deterministic square spiral offsets.

    Radius 0 returns only (0,0).
    """
    offsets: list[tuple[int, int]] = [(0, 0)]

    for r in range(1, radius + 1):
        # top
        for dx in range(-r, r + 1):
            offsets.append((-r, dx))
        # right
        for dy in range(-r + 1, r + 1):
            offsets.append((dy, r))
        # bottom
        for dx in range(r - 1, -r - 1, -1):
            offsets.append((r, dx))
        # left
        for dy in range(r - 1, -r, -1):
            offsets.append((dy, -r))

    return tuple(offsets)


def spiral_search(
    center_y: int,
    center_x: int,
    height: int,
    width: int,
    max_radius: int | None = None,
) -> Iterable[tuple[int, int]]:
    """
    Yield valid coordinates in deterministic spiral order.
    """
    if max_radius is None:
        max_radius = max(height, width)

    for r in range(max_radius + 1):
        for dy, dx in spiral_offsets(r):
            y = center_y + dy
            x = center_x + dx
            if 0 <= y < height and 0 <= x < width:
                yield y, x


__all__ = [
    "FPN_STRIDES",
    "assign_fpn_level",
    "box_width_height",
    "box_center",
    "image_to_feature_coords",
    "feature_cell_box",
    "clip_feature_coords",
    "intersection_area",
    "overlap_fraction",
    "spiral_offsets",
    "spiral_search",
    "get_fpn_stride",
]