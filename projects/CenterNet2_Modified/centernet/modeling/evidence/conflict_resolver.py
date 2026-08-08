"""
Conflict resolution for Evidence-based Instance Learning.

This module resolves collisions between feature-space assignments by relocating
conflicting centers using a deterministic spiral search. Every GT instance is
assigned to exactly one unique feature location within its FPN level.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from torch import Tensor

from .structures import (
    AssignmentMetadata,
    AssignmentRecord,
    CanonicalAssignment,
)
from .utils import spiral_search


class ConflictResolver:
    """
    Resolve assignment conflicts using deterministic spiral relocation.

    Occupancy is tracked independently for every (image, level) pair.
    """

    def __init__(self, max_search_radius: int | None = None) -> None:
        self.max_search_radius = max_search_radius

    def __call__(
        self,
        features: List[Tensor],
        assignments: List[AssignmentRecord],
    ) -> AssignmentMetadata:
        """
        Resolve all assignment conflicts.

        Parameters
        ----------
        features:
            FPN feature tensors.
        assignments:
            Initial feature-space assignments.

        Returns
        -------
        AssignmentMetadata
            Canonical conflict-free assignments.
        """
        occupancy: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
        resolved: List[CanonicalAssignment] = []

        ordered = sorted(
            assignments,
            key=lambda a: (
                a.image_index,
                a.level,
                a.feature_y,
                a.feature_x,
                a.instance_index,
            ),
        )

        for assignment in ordered:
            feature = features[assignment.level]
            _, _, height, width = feature.shape

            key = (assignment.image_index, assignment.level)
            occupied = occupancy.setdefault(key, set())

            y, x = self._find_location(
                occupied=occupied,
                center_y=assignment.feature_y,
                center_x=assignment.feature_x,
                height=height,
                width=width,
            )
                
            occupied.add((y, x))

            resolved.append(
                CanonicalAssignment(
                    image_index=assignment.image_index,
                    instance_index=assignment.instance_index,
                    level=assignment.level,
                    class_id=assignment.class_id,
                    feature_y=y,
                    feature_x=x,
                    original_y=assignment.feature_y,
                    original_x=assignment.feature_x,
                    stride=assignment.stride,
                    box=assignment.box,
                    center=assignment.center,
                    height=height,
                    width=width,
                )
            )

        return AssignmentMetadata(assignments=resolved)

    def _find_location(
        self,
        occupied: Set[Tuple[int, int]],
        center_y: int,
        center_x: int,
        height: int,
        width: int,
    ) -> Tuple[int, int]:
        """
        Locate the nearest available feature cell using deterministic
        spiral traversal.
        """
        for y, x in spiral_search(
            center_y=center_y,
            center_x=center_x,
            height=height,
            width=width,
            max_radius=self.max_search_radius,
        ):
            if (y, x) not in occupied:
                return y, x

        raise RuntimeError(
            "Unable to resolve assignment conflict because every feature "
            "location is occupied."
        )


__all__ = [
    "ConflictResolver",
]