"""Post-delivery reason contract and evaluation for human-labeled conversations."""
from collections.abc import Iterable
from enum import StrEnum

from pydantic import Field, model_validator
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .schema import Strict

TAXONOMY_VERSION = "1"


class ReturnReason(StrEnum):
    SIZE_OR_FIT = "size_or_fit"
    DAMAGED = "damaged"
    DEFECTIVE = "defective"
    WRONG_ITEM = "wrong_item"
    INCOMPATIBLE = "incompatible"
    NOT_AS_DESCRIBED = "not_as_described"
    MISSING_PARTS = "missing_parts"
    CHANGED_MIND = "changed_mind"
    OTHER = "other"
    UNKNOWN = "unknown"


class ReturnReasons(Strict):
    reasons: list[ReturnReason] = Field(min_length=1, max_length=len(ReturnReason))

    @model_validator(mode="after")
    def validate_reasons(self):
        unique = set(self.reasons)
        if len(unique) != len(self.reasons):
            raise ValueError("Duplicate reasons")
        if ReturnReason.UNKNOWN in unique and len(unique) > 1:
            raise ValueError("Unknown must be the only reason")
        return self


def evaluate_reasons(pairs: Iterable[tuple[ReturnReasons, ReturnReasons]]) -> dict:
    """Compute multi-label metrics from explicitly paired reference and predicted labels."""
    labels = list(ReturnReason)
    references, predictions = [], []
    for reference, prediction in pairs:
        references.append([int(label in reference.reasons) for label in labels])
        predictions.append([int(label in prediction.reasons) for label in labels])
    if not references:
        raise ValueError("At least one labeled conversation is required")
    precision, recall, f1, support = precision_recall_fscore_support(
        references, predictions, average=None, zero_division=0,
    )
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        "conversation_count": len(references),
        "exact_match": sum(a == b for a, b in zip(references, predictions)) / len(references),
        "micro_f1": float(f1_score(references, predictions, average="micro", zero_division=0)),
        "per_reason": {
            label.value: {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
    }
