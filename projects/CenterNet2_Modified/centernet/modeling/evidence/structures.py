"""
Data structures for the Evidence-based Instance Learning package.

This module defines immutable metadata containers and target structures shared
across the package. It intentionally contains no target generation logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Iterator

import torch
from torch import Tensor


@dataclass( frozen=True)
class LevelAssignment:
    """
    Assignment of a single GT instance to one FPN level.

    Attributes:
        image_index:
            Batch index.
        instance_index:
            GT index within the image.
        level:
            FPN level index (0=P3 ... 4=P7).
        class_id:
            Ground-truth class.
        box:
            Ground-truth box in XYXY image coordinates.
        center:
            Box center in image coordinates.
        stride:
            Effective stride of the assigned FPN level.
    """

    image_index: int
    instance_index: int
    level: int
    class_id: int
    box: Tensor
    center: Tensor
    stride: int


@dataclass( frozen=True)
class AssignmentRecord:
    """
    Feature-space assignment before conflict resolution.
    """

    image_index: int
    instance_index: int
    level: int
    class_id: int
    feature_y: int
    feature_x: int
    stride: int
    box: Tensor
    center: Tensor
    height: Optional[int] = None
    width: Optional[int] = None


@dataclass( frozen=True)
class CanonicalAssignment:
    """
    Final conflict-free feature-space assignment.
    """

    image_index: int
    instance_index: int
    level: int
    class_id: int
    feature_y: int
    feature_x: int
    original_y: int
    original_x: int
    stride: int
    box: Tensor
    center: Tensor
    height: Optional[int] = None
    width: Optional[int] = None


@dataclass
class AssignmentMetadata:
    """
    Complete assignment metadata for a batch.
    """

    assignments: List[CanonicalAssignment] = field(default_factory=list)

    def by_level(self, level: int) -> List[CanonicalAssignment]:
        return [a for a in self.assignments if a.level == level]

    def by_image(self, image_index: int) -> List[CanonicalAssignment]:
        return [a for a in self.assignments if a.image_index == image_index]

    def __iter__(self) -> Iterator[CanonicalAssignment]:
        """Allows direct iteration over self.assignments"""
        return iter(self.assignments)

    def __len__(self) -> int:
        return len(self.assignments)
# @dataclass()
# class AssignmentMetadata:
#     """
#     Complete assignment metadata for a batch.
#     """

#     assignments: List[CanonicalAssignment] = field(default_factory=list)

#     def by_level(self, level: int) -> List[CanonicalAssignment]:
#         return [a for a in self.assignments if a.level == level]

#     def by_image(self, image_index: int) -> List[CanonicalAssignment]:
#         return [a for a in self.assignments if a.image_index == image_index]

#     def __len__(self) -> int:
#         return len(self.assignments)


@dataclass()
class ClassificationTargets:
    """
    Per-level classification supervision.

    Each tensor has shape (B, 1, H, W).
    """

    tensors: List[Tensor]

    def to(self, device: torch.device | str) -> "ClassificationTargets":
        return ClassificationTargets([t.to(device) for t in self.tensors])

    def clone(self) -> "ClassificationTargets":
        return ClassificationTargets([t.clone() for t in self.tensors])


@dataclass()
class InstanceTargets:
    """
    Per-level instance supervision.

    Each tensor has shape (B, 1, H, W).
    """

    tensors: List[Tensor]

    def to(self, device: torch.device | str) -> "InstanceTargets":
        return InstanceTargets([t.to(device) for t in self.tensors])

    def clone(self) -> "InstanceTargets":
        return InstanceTargets([t.clone() for t in self.tensors])


@dataclass()
class EvidenceTargets:
    """
    Full supervision package returned by the generator.
    """

    classification: ClassificationTargets
    instance_similarity: InstanceTargets
    assignments: AssignmentMetadata

    def to(self, device: torch.device | str) -> "EvidenceTargets":
        return EvidenceTargets(
            classification=self.classification.to(device),
            instance_similarity=self.instance.to(device),
            assignments=self.assignments,
        )


__all__ = [
    "LevelAssignment",
    "AssignmentRecord",
    "CanonicalAssignment",
    "AssignmentMetadata",
    "ClassificationTargets",
    "InstanceTargets",
    "EvidenceTargets",
]