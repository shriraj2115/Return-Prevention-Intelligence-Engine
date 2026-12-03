"""Run an offline text-turn simulation with a scripted model response."""
import argparse
import json

import httpx

from .decision import decide
from .sarvam import ExtractionUnavailable, extract
from .schema import DecisionRequest, Evidence, ShipmentContext

TURNS = {
    "hi": "मैं पार्सल लेना चाहता हूँ। आज घर पर नहीं हूँ, शाम को फिर कोशिश करें।",
    "en": "I'd like the parcel. I'm away from home. Please try again in the evening.",
}


def simulate(language: str, *, response_mode: str = "valid"):
    text = TURNS[language]
    scripted_evidence = {"intent": "reschedule", "reason": "unavailable",
                         "requested_window": "evening"}

    def responder(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.method != "POST" or body["messages"][-1]["content"] != text:
            raise ValueError("Unexpected simulated extraction request")
        if response_mode == "timeout":
            raise httpx.ReadTimeout("Simulated model timeout", request=request)
        content = "{invalid" if response_mode == "invalid-json" else json.dumps(scripted_evidence)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}}],
        })

    with httpx.Client(transport=httpx.MockTransport(responder)) as client:
        try:
            evidence = extract(text, client=client)
            extraction_status = "ok"
        except ExtractionUnavailable:
            evidence = Evidence()
            extraction_status = "unavailable"

    request = DecisionRequest(
        context=ShipmentContext(shipment_id="SYNTH-VOICE-001", status="ndr",
                                remaining_attempts=1, reattempt_supported=True),
        evidence=evidence,
    )
    decision = decide(request)
    return {
        "mode": "scripted_text_simulation",
        "language": language,
        "extraction_status": extraction_status,
        "evidence": evidence.model_dump(),
        "decision": decision,
        "awaiting_confirmation": decision["action"] == "request_reattempt",
        "courier_contacted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=TURNS, default="hi")
    parser.add_argument("--response", choices=("valid", "timeout", "invalid-json"), default="valid")
    args = parser.parse_args()
    print(json.dumps(simulate(args.language, response_mode=args.response), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
