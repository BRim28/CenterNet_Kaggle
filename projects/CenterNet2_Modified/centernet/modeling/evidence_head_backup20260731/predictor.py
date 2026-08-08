"""
Prediction utilities for the Evidence prediction head.

This module converts raw evidence logits into probability maps for inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import Tensor
from torch import nn


@dataclass()
class EvidencePredictions:
    """
    Container for inference outputs.

    Attributes
    ----------
    classification:
        Per-level classification probability maps.
    instance:
        Per-level instance probability maps.
    """

    classification: List[Tensor]
    instance: List[Tensor]


class EvidencePredictor(nn.Module):
    """
    Thin inference wrapper for evidence prediction heads.
    """

    def __init__(
        self,
        classification_threshold: float = 0.5,
        instance_threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.classification_threshold = classification_threshold
        self.instance_threshold = instance_threshold

    @torch.no_grad()
    def forward(
        self,
        pred_cls: List[Tensor],
        pred_inst: List[Tensor],
    ) -> EvidencePredictions:
        """
        Convert logits to probability maps.

        Parameters
        ----------
        pred_cls:
            Classification logits from EvidenceHead.
        pred_inst:
            Instance logits from EvidenceHead.

        Returns
        -------
        EvidencePredictions
        """
        cls_probs = [torch.sigmoid(x) for x in pred_cls]
        inst_probs = [torch.sigmoid(x) for x in pred_inst]

        return EvidencePredictions(
            classification=cls_probs,
            instance=inst_probs,
        )


__all__ = [
    "EvidencePredictions",
    "EvidencePredictor",
]