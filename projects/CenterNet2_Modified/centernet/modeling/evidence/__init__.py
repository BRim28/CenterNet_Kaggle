"""
Evidence-based Instance Learning package.

This package provides production-quality target generation, assignment,
conflict resolution, and loss computation utilities for Detectron2-based
instance detection models.

Public API:
    EvidenceTargetGenerator
"""

from .structures import (
    AssignmentMetadata,
    AssignmentRecord,
    CanonicalAssignment,
    ClassificationTargets,
    EvidenceTargets,
    InstanceTargets,
    LevelAssignment,
)

from .evidence_target_generator import EvidenceTargetGenerator

__all__ = [
    "AssignmentMetadata",
    "AssignmentRecord",
    "CanonicalAssignment",
    "ClassificationTargets",
    "EvidenceTargets",
    "InstanceTargets",
    "LevelAssignment",
    "EvidenceTargetGenerator",
]