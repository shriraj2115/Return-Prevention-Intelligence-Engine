import pytest
from engine.schema import DecisionRequest
from engine.decision import decide
from engine.metrics import compare
from engine.train import CHECKOUT, NDR, generate

def request(intent="reschedule", reason="unavailable", status="ndr"):
    return DecisionRequest.model_validate(dict(context=dict(shipment_id="demo",status=status,
        remaining_attempts=2,reattempt_supported=True),evidence=dict(intent=intent,reason=reason,requested_window="evening")))

def test_eligible():
    r=decide(request())
    assert r["action"]=="request_reattempt" and not r["window_guaranteed"]

@pytest.mark.parametrize("intent",["return","cancel"])
def test_customer_choice(intent):
    assert decide(request(intent=intent))["action"]=="human_merchant_resolution"

def test_disputed():
    assert decide(request(reason="disputed"))["action"]=="human_review"

def test_stale_status():
    assert decide(request(status="rto"))["action"]=="human_review"

def test_metrics():
    assert compare(1000,260,1000,200,200,8000)["estimated_net_logistics_savings"]==pytest.approx(4000)

def test_feature_leakage_boundary():
    assert "ndr_reason" not in CHECKOUT and "is_rto" not in NDR
    assert set(NDR).issubset(generate(100).columns)
