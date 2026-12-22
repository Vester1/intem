from fastapi.testclient import TestClient
from intem.api import api, get_app


def test_local_api(indexed, monkeypatch):
    monkeypatch.setattr("intem.api.get_app", lambda: indexed)
    with TestClient(api) as client:
        assert client.get("/health").json()["chunks"] == 1
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.put("/users/alice/profile", json={"course": 10}).status_code == 422
        assert client.put("/users/alice/profile", json={"course": 3}).status_code == 200
        response = client.post("/ask", json={"question": "Как ликвидируется задолженность?", "user_id": "alice"})
        assert response.status_code == 200
        assert response.json()["profile"]["course"] == 3
        assert not response.json()["refused"]
        assert client.delete("/users/alice/memory").status_code == 200


def test_api_returns_gateway_timeout(indexed, monkeypatch):
    from intem.runtime import RequestDeadlineExceeded
    def expired(*args, **kwargs):
        raise RequestDeadlineExceeded('Истёк общий лимит времени запроса.')
    monkeypatch.setattr(indexed, 'ask', expired)
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as client:
        response = client.post('/ask', json={'question': 'Какие условия перевода?'})
    assert response.status_code == 504
    assert 'лимит' in response.json()['detail']


def test_question_without_provider_settings_reports_configuration_error(tmp_path, monkeypatch):
    from intem.config import Settings
    from intem.graph import Application

    app = Application(Settings(db=str(tmp_path / "unconfigured.sqlite3")))
    monkeypatch.setattr("intem.api.get_app", lambda: app)
    with TestClient(api) as client:
        response = client.post("/ask", json={"question": "Какие условия перевода?"})
        assert response.status_code == 503
        assert "INTEM_LLM_API_KEY" in response.json()["detail"]
