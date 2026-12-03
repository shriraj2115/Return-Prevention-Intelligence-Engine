import httpx
import pytest
from engine.sarvam import ExtractionUnavailable, extract
from engine.voice_sim import simulate


@pytest.mark.parametrize("language", ["hi", "en"])
def test_scripted_voice_turn_stops_for_confirmation(language):
    result = simulate(language)
    assert result["decision"]["action"] == "request_reattempt"
    assert result["decision"]["window_guaranteed"] is False
    assert result["awaiting_confirmation"] is True
    assert result["courier_contacted"] is False


def test_invalid_model_json_cannot_create_evidence():
    def responder(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "{invalid"}}]})

    with httpx.Client(transport=httpx.MockTransport(responder)) as client:
        with pytest.raises(ExtractionUnavailable):
            extract("Please try again.", client=client)


@pytest.mark.parametrize("response_mode", ["timeout", "invalid-json"])
def test_failed_extraction_requires_clarification(response_mode):
    result = simulate("en", response_mode=response_mode)
    assert result["extraction_status"] == "unavailable"
    assert result["evidence"]["intent"] == "unknown"
    assert result["decision"]["action"] == "clarify"
    assert result["awaiting_confirmation"] is False
    assert result["courier_contacted"] is False
