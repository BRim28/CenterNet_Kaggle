# """
# Evidence prediction head package.
# """

# from .classification_head import EvidenceClassificationHead
# from .instance_head import EvidenceInstanceHead
# from .evidence_head import EvidenceHead

# __all__ = [
#     "EvidenceClassificationHead",
#     "EvidenceInstanceHead",
#     "EvidenceHead",
# ]
# evidence_head/__init__.py

from .classification_head import EvidenceClassificationHead
from .instance_head import EvidenceInstanceHead
from .evidence_head import EvidenceHead
from .predictor import (
    EvidencePredictions,
    EvidencePredictor,
)

__all__ = [
    "EvidenceClassificationHead",
    "EvidenceInstanceHead",
    "EvidenceHead",
    "EvidencePredictions",
    "EvidencePredictor",
]