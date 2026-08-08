"""
Evidence target generator.

This module provides the public entry point for evidence-based target generation.
It orchestrates assignment, conflict resolution, target generation, and optional
loss computation without reimplementing lower-level logic.
"""

from __future__ import annotations

from typing import List

from torch import Tensor
from torch import nn

from detectron2.structures import ImageList, Instances

from .assignment import (
    AssignmentBuilder,
    ClassificationTargetGenerator,
    FPNAssigner,
)
from .conflict_resolver import ConflictResolver
from .instance_targets import InstanceTargetGenerator
from .structures import EvidenceTargets


class EvidenceTargetGenerator(nn.Module):
    """
    Public API for Evidence-based Instance Learning.

    Usage
    -----
    >>> generator = EvidenceTargetGenerator()
    >>> targets = generator(images, features, gt_instances)

    or

    >>> targets, losses = generator(
    ...     images,
    ...     gt_instances,
    ...     pred_cls,
    ...     pred_inst,
    ... )
    """

    def __init__(
        self,
        *,
        conflict_search_radius: int | None = None,
        strides: List[int] = [8, 16, 32, 64, 128],
        num_classes: int = 1,
    ) -> None:
        super().__init__()

        self.strides = strides
        self.assigner = FPNAssigner()
        self.assignment_builder = AssignmentBuilder()
        self.conflict_resolver = ConflictResolver(
            max_search_radius=conflict_search_radius,
        )

        self.cls_target_generator = ClassificationTargetGenerator()
        self.inst_target_generator = InstanceTargetGenerator()
        self.num_classes = num_classes

    def forward(
        self,
        gt_instances: List[Instances],
        pred_cls: List[Tensor] | None = None,
    ):
        """
        Generate supervision targets.

        Parameters
        ----------
        images
            Detectron2 ImageList. Included for API compatibility.
        features
            List of FPN feature tensors.
        gt_instances
            Detectron2 Instances with gt_boxes and gt_classes.
        pred_cls
            Optional classification logits.
        pred_inst
            Optional instance logits.

        Returns
        -------
        EvidenceTargets

        or

        (EvidenceTargets, Dict[str, Tensor])
        """

        level_assignments = self.assigner(
            gt_instances,
            self.strides,
        )

        assignment_records = self.assignment_builder(
            pred_cls,
            level_assignments,
        )

        metadata = self.conflict_resolver(
            pred_cls,
            assignment_records,
        )

        cls_targets = self.cls_target_generator(
            pred_cls,
            metadata,
            num_classes=self.num_classes,
        )

        inst_targets = self.inst_target_generator(
            pred_cls,
            metadata,
        )

        targets = EvidenceTargets(
            classification=cls_targets,
            instance_similarity=inst_targets,
            assignments=metadata,
        )

        return targets


__all__ = [
    "EvidenceTargetGenerator",
]