"""
Instance target generation for Evidence-based Instance Learning.

This module generates dense instance supervision maps from canonical
feature-space assignments. Supervision is restricted to the local projected
bounding-box neighborhood and each cell receives the normalized overlap:

    target = intersection(gt_box, feature_cell) / feature_cell_area

The canonical center location is always assigned a value of 1.0.
"""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor

from .structures import AssignmentMetadata, InstanceTargets
from .utils import (
    feature_cell_box,
    overlap_fraction,
)

from collections import defaultdict


class InstanceTargetGenerator:
    """
    Generate dense instance supervision targets.
    """
    def __call__(
        self,
        features: List[Tensor],
        instance: AssignmentMetadata,
    ) -> InstanceTargets:
        level_groups = defaultdict(list)                
        all_gt_instances = []
        for inst in instance:
            level_groups[inst.level].append(inst)
        for level_idx, level_insts in level_groups.items():
            level_gt_instances = []
            for inst in level_insts:
                single_gt = {
                    'level': level_idx,
                    'image_index':inst.image_index,
                    'feature_y': inst.feature_y,
                    'feature_x': inst.feature_x,
                    'similarity_map': self.generate_target_map(
                        device=features[level_idx].device,
                        dtype=features[level_idx].dtype,
                        feature_size=features[level_idx].shape[-2:],  
                        instance=inst,
                    )
                }
                level_gt_instances.append(single_gt)
            all_gt_instances.extend(level_gt_instances)
        return all_gt_instances

    def generate_target_map(
        self,
        device: torch.device,
        dtype: torch.dtype,
        feature_size: Tuple[int, int],
        instance: AssignmentMetadata,
    ) -> InstanceTargets:
        device = device
        dtype = dtype
        h, w = feature_size
        target = torch.zeros(
                    (1, h, w),
                    device=device,
                    dtype=dtype,
                )
        stride = instance.stride

        box = instance.box

        x0 = max(0, int(torch.floor(box[0] / stride).item()))
        y0 = max(0, int(torch.floor(box[1] / stride).item()))
        x1 = min(w - 1, int(torch.ceil(box[2] / stride).item()) - 1)
        y1 = min(h - 1, int(torch.ceil(box[3] / stride).item()) - 1)

        if x1 < x0 or y1 < y0:
            x0 = x1 = instance.feature_x
            y0 = y1 = instance.feature_y

        for fy in range(y0, y1 + 1):
            for fx in range(x0, x1 + 1):
                cell_box = feature_cell_box(
                    fy,
                    fx,
                    stride,
                    device=device,
                )

                value = overlap_fraction(box, cell_box).to(dtype)

                current = target[
                    0,
                    fy,
                    fx,
                ]

                target[
                    0,
                    fy,
                    fx,
                ] = torch.maximum(current, value)

        target[
            0,
            instance.feature_y,
            instance.feature_x,
        ] = torch.tensor(
            1.0,
            device=device,
            dtype=dtype,
        )
        return target

__all__ = [
    "InstanceTargetGenerator",
]