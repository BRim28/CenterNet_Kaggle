"""
Copied from instance targets and then modified.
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


class RetrievalTargetGenerator:
    """
    Generate dense retrieval supervision targets.
    """
    def __call__(
        self,
        input_shape,
        dtype,
        device,
        instance: AssignmentMetadata,
        retrieval_scaling_factor:int = 4,
    ) -> torch.Tensor:
        h, w = input_shape
        # target is scaled to image size using retrieval_scaling_factor
        target = torch.zeros(
                    (1, 1, h * retrieval_scaling_factor, w * retrieval_scaling_factor),
                    device=device,
                    dtype=dtype,
                )

        box = instance.box

        x0 = max(0, int(box[0]))
        y0 = max(0, int(box[1]))
        x1 = min(w * retrieval_scaling_factor - 1, int(box[2]))
        y1 = min(h * retrieval_scaling_factor - 1, int(box[3]))

        if x1 < x0 or y1 < y0:
            x0 = x1 = instance.center[0]
            y0 = y1 = instance.center[1]

        target[
            0,
            0,
            y0:y1+1,
            x0:x1+1,
        ] = 1.0
        return target

__all__ = [
    "RetrievalTargetGenerator",
]