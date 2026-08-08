"""
Assignment utilities for Evidence-based Instance Learning.

This module assigns every GT instance to a single FPN level, computes feature
coordinates, and generates sparse classification targets before conflict
resolution.
"""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor
from detectron2.structures import Instances

from .structures import (
    AssignmentMetadata,
    AssignmentRecord,
    ClassificationTargets,
    LevelAssignment,
)
from .utils import (
    assign_fpn_level,
    assign_level_from_min_side,
    box_center,
    box_width_height,
    clip_feature_coords,
    image_to_feature_coords,
)


class FPNAssigner:
    """
    Assign ground-truth instances to FPN levels.
    """

    def __call__(
        self,
        gt_instances: List[Instances],
        strides: List[int] = [8, 16, 32, 64, 128],
    ) -> List[LevelAssignment]:
        assignments: List[LevelAssignment] = []

        for image_index, instances in enumerate(gt_instances):
            if len(instances) == 0:
                continue

            boxes = instances.gt_boxes.tensor
            classes = instances.gt_classes

            for instance_index, (box, cls) in enumerate(zip(boxes, classes)):
                width, height = box_width_height(box)
                # level = assign_fpn_level(
                #     float(width.item()),
                #     float(height.item()),
                # )
                level = assign_level_from_min_side(
                    float(width.item()),
                    float(height.item()),
                    FPN_STRIDES=strides,
                )
                stride = strides[level]

                assignments.append(
                    LevelAssignment(
                        image_index=image_index,
                        instance_index=instance_index,
                        level=level,
                        class_id=int(cls.item()),
                        box=box,
                        center=box_center(box),
                        stride=stride,
                    )
                )

        return assignments


class AssignmentBuilder:
    """
    Convert image-space assignments into feature-space assignments.
    """

    def __call__(
        self,
        features: List[Tensor],
        assignments: List[LevelAssignment],
    ) -> List[AssignmentRecord]:

        records: List[AssignmentRecord] = []

        for assignment in assignments:
            feature = features[assignment.level]
            _, _, h, w = feature.shape

            fy, fx = image_to_feature_coords(
                assignment.center,
                assignment.stride,
            )

            fy, fx = clip_feature_coords(fy, fx, h, w)
            
            records.append(
                AssignmentRecord(
                    image_index=assignment.image_index,
                    instance_index=assignment.instance_index,
                    level=assignment.level,
                    class_id=assignment.class_id,
                    feature_y=fy,
                    feature_x=fx,
                    stride=assignment.stride,
                    box=assignment.box,
                    center=assignment.center,
                    height=h,
                    width=w,
                )
            )

        return records


class ClassificationTargetGenerator:
    """
    Generate sparse classification targets.

    Targets contain a single positive location for every assignment.
    Conflict resolution is intentionally performed by the dedicated
    conflict_resolver module before invoking this generator.
    """

    def __call__(
        self,
        features: List[Tensor],
        metadata: AssignmentMetadata,
        num_classes:int = None,
    ) -> ClassificationTargets:
        tensors: List[Tensor] = []

        device = features[0].device
        dtype = features[0].dtype

        for feature in features:
            if num_classes is None:
                b, num_classes, h, w = feature.shape
            else:
                b, _, h, w = feature.shape
            
            tensors.append(
                torch.zeros(
                    (b, num_classes, h, w),
                    device=device,
                    dtype=dtype,
                )
            )

        for assignment in metadata.assignments:
            tensors[assignment.level][
                assignment.image_index,
                assignment.class_id,
                assignment.feature_y,
                assignment.feature_x,
            ] = 1.0

        return ClassificationTargets(tensors=tensors)


def build_assignment_metadata(
    records: List[AssignmentRecord],
) -> AssignmentMetadata:
    """
    Convert assignment records into metadata.

    This helper exists so later stages have a stable public API.
    Canonical assignments produced by the conflict resolver should be
    wrapped using the same metadata container.
    """
    return AssignmentMetadata(assignments=list(records))  # type: ignore[arg-type]


__all__ = [
    "FPNAssigner",
    "AssignmentBuilder",
    "ClassificationTargetGenerator",
    "build_assignment_metadata",
]