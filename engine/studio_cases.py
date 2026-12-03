"""Fixed synthetic call fixtures for the interactive studio."""
import json

import httpx

from .sarvam import extract
from .schema import Evidence, NDRFeatures, ShipmentContext

FEATURES = NDRFeatures(
    order_value=1499, payment_method="COD", previous_orders=5,
    historical_rto_rate=.2, sku_return_rate=.22, route_rto_rate=.18,
    estimated_delivery_days=5, address_complete=True, delay_days=2,
    attempts=1, ndr_reason="unavailable",
)
CONTEXT = ShipmentContext(shipment_id="RPIE-1042", status="ndr",
                          remaining_attempts=1, reattempt_supported=True)


CASES = {
    "retry": ("Retry requested", "Aaj ghar pe nahi hoon. Shaam ko phir se try karo.",
              Evidence(intent="reschedule", reason="unavailable", requested_window="evening")),
    "dispute": ("Attempt disputed", "Mujhe delivery wale ka koi call nahi aaya.",
                Evidence(reason="disputed")),
    "unclear": ("Intent unclear", "Abhi mujhe pata nahi. Baad mein baat karte hain.",
                Evidence()),
}


def catalog():
    return {
        "features": FEATURES.model_dump(),
        "context": CONTEXT.model_dump(),
        "cases": [
            {"id": case_id, "label": label, "transcript": transcript}
            for case_id, (label, transcript, _) in CASES.items()
        ],
    }


def extract_case(case_id: str, text: str) -> Evidence:
    _, transcript, evidence = CASES[case_id]
    if text != transcript:
        raise ValueError("The transcript must match the selected synthetic scenario")

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["messages"][-1]["content"] != transcript:
            raise ValueError("Unexpected transcript in fixture")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": evidence.model_dump_json()}}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        return extract(text, client=client)
