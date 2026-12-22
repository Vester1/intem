import httpx
from intem.llm import LLM
from intem.config import Settings
from intem.models import Plan


def test_compatible_chat_transport_and_validation(monkeypatch):
    original_client = httpx.Client
    def handler(request):
        import json
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["response_format"] == {"type": "json_object"}
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": '{"queries":["перевод"]}'}}]})
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original_client(transport=httpx.MockTransport(handler)))
    llm = LLM(Settings(model="test-model", api_key="test-key"))
    assert llm.structured("План", {"question": "Как перевестись?"}, Plan).queries == ["перевод"]
