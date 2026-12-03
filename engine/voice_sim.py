"""Run an offline text-turn simulation with a scripted model response."""
import argparse
import json

import httpx

from .decision import decide
from .sarvam import extract
from .schema import DecisionRequest, ShipmentContext

TURNS = {
    "hi": "मैं पार्सल लेना चाहता हूँ। आज घर पर नहीं हूँ, शाम को फिर कोशिश करें।",
    "en": "I'd like the parcel. I'm away from home. Please try again in the evening.",
}


def simulate(language: str):
    text = TURNS[language]
    scripted_evidence = {"intent": "reschedule", "reason": "unavailable",
                         "requested_window": "evening"}

    def responder(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.method != "POST" or body["messages"][-1]["content"] != text:
            raise ValueError("Unexpected simulated extraction request")
        return httpx.Response(200, json={
            "choices": [{"message": {"content": json.dumps(scripted_evidence)}}],
        })

    with httpx.Client(transport=httpx.MockTransport(responder)) as client:
        evidence = extract(text, client=client)

    request = DecisionRequest(
        context=ShipmentContext(shipment_id="SYNTH-VOICE-001", status="ndr",
                                remaining_attempts=1, reattempt_supported=True),
        evidence=evidence,
    )
    decision = decide(request)
    return {
        "mode": "scripted_text_simulation",
        "language": language,
        "evidence": evidence.model_dump(),
        "decision": decision,
        "awaiting_confirmation": decision["action"] == "request_reattempt",
        "courier_contacted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=TURNS, default="hi")
    args = parser.parse_args()
    print(json.dumps(simulate(args.language), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
