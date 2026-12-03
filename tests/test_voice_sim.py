import httpx
import pytest
from pydantic import ValidationError

from engine.sarvam import extract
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
        with pytest.raises(ValidationError):
            extract("Please try again.", client=client)
