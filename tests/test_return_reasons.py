import pytest
from pydantic import ValidationError

from engine.return_reasons import ReturnReasons, evaluate_reasons


def test_multilabel_and_unknown_are_measured_explicitly():
    report = evaluate_reasons([
        (ReturnReasons(reasons=["damaged", "missing_parts"]), ReturnReasons(reasons=["damaged"])),
        (ReturnReasons(reasons=["unknown"]), ReturnReasons(reasons=["unknown"])),
    ])
    assert report["exact_match"] == .5
    assert report["micro_f1"] == pytest.approx(.8)
    assert report["per_reason"]["missing_parts"]["recall"] == 0
    assert report["per_reason"]["unknown"]["support"] == 1


@pytest.mark.parametrize("reasons", [[], ["unknown", "damaged"], ["damaged", "damaged"]])
def test_ambiguous_return_labels_are_rejected(reasons):
    with pytest.raises(ValidationError):
        ReturnReasons(reasons=reasons)
