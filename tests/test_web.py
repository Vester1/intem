import json
from fastapi.testclient import TestClient
from intem.api import api
from intem.runtime import RequestDeadlineExceeded


def events(text):
    result = []
    for frame in text.split('\n\n'):
        if not frame.strip():
            continue
        lines = frame.splitlines()
        event = next(line[7:] for line in lines if line.startswith('event: '))
        data = next(line[6:] for line in lines if line.startswith('data: '))
        result.append((event, json.loads(data)))
    return result


def test_website_and_assets_are_served_without_keys(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as client:
        home = client.get('/')
        assert home.status_code == 200 and 'text/html' in home.headers['content-type']
        assert '<title>Intem</title>' in home.text
        assert 'Новый чат' in home.text
        assert 'Профиль' not in home.text and 'Как это работает' not in home.text
        assert 'HttpOnly' in home.headers['set-cookie']
        for asset in ['app.js', 'styles.css', 'favicon.svg']:
            response = client.get('/assets/' + asset)
            assert response.status_code == 200
            assert 'INTEM_LLM_API_KEY' not in response.text
        assert client.get('/.env').status_code == 404
        assert client.get('/assets/../config.py').status_code == 404


def test_public_library_excludes_vectors_and_private_paths(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as client:
        library = client.get('/sources').json()
        assert library['count'] == 1
        assert library['sources'][0]['url'] == 'https://mephi.ru/test-fixture.pdf'
        assert 'vector' not in json.dumps(library)
        assert 'file' not in library['sources'][0]
        health = client.get('/health').json()
        assert health['sources'] == 1 and health['model'] == 'test-model'
        assert 'api_key' not in health


def test_stream_has_real_stages_and_result(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as client:
        response = client.post('/ask/stream', json={'question': 'Как ликвидируется задолженность?'})
        assert response.status_code == 200
        assert 'text/event-stream' in response.headers['content-type']
        received = events(response.text)
    assert received[0][0] == 'connected'
    stages = [data['stage'] for event, data in received if event == 'progress' and data.get('event') == 'stage_start']
    assert stages == ['memory_load', 'plan', 'retrieve', 'draft', 'check', 'judge', 'finish', 'memory_save']
    result = next(data for event, data in received if event == 'result')
    assert not result['refused']
    assert 'Источники:' in result['answer']


def test_stream_reports_timeout_without_traceback_or_secrets(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    def expired(*args, **kwargs):
        raise RequestDeadlineExceeded('Истёк общий лимит времени запроса.')
    monkeypatch.setattr(indexed, 'ask', expired)
    with TestClient(api) as client:
        received = events(client.post('/ask/stream', json={'question': 'Каковы условия перевода?'}).text)
    error = next(data for event, data in received if event == 'error')
    assert error['code'] == 'timeout' and 'лимит' in error['message']
    assert not any(event == 'result' for event, _ in received)


def test_profile_roundtrip_is_per_browser_user(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as client:
        assert client.get('/users/alice/profile').json()['course'] is None
        assert client.put('/users/alice/profile', json={'course': 2, 'faculty': 'ИИКС'}).status_code == 200
        assert client.get('/users/alice/profile').json()['course'] == 2
        assert client.get('/users/bob/profile').json()['course'] is None


def test_browser_chat_restores_only_its_own_session(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as browser, TestClient(api) as other_browser:
        browser.get('/')
        other_browser.get('/')
        request = {'question': 'Как ликвидируется задолженность?', 'session_id': 'one', 'user_id': 'spoofed'}
        stream = events(browser.post('/ask/stream', json=request).text)
        answer = next(data['answer'] for name, data in stream if name == 'result')
        assert browser.get('/chat/one').json() == [{'question': request['question'], 'answer': answer}]
        assert browser.get('/chat/two').json() == []
        assert other_browser.get('/chat/one').json() == []
        assert indexed.memory.conversation('spoofed', 'one') == []


def test_chat_post_returns_answer_and_uses_browser_history(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    with TestClient(api) as browser, TestClient(api) as other_browser:
        question = 'Как ликвидируется задолженность?'
        assert browser.post('/chat/one', json={'question': 'я'}).status_code == 422
        response = browser.post('/chat/one', json={'question': question, 'user_id': 'spoofed'})
        assert response.status_code == 200 and 'HttpOnly' in response.headers['set-cookie']
        assert response.headers['cache-control'] == 'no-store'
        answer = response.json()['answer']
        assert 'https://mephi.ru/test-fixture.pdf#page=1' in answer
        assert browser.get('/chat/one').json() == [{'question': question, 'answer': answer}]
        assert browser.get('/chat/two').json() == []
        assert other_browser.get('/chat/one').json() == []
        assert indexed.memory.conversation('spoofed', 'one') == []


def test_chat_post_reports_provider_timeout_and_allows_retry(indexed, monkeypatch):
    monkeypatch.setattr('intem.api.get_app', lambda: indexed)
    ask = indexed.ask

    def expired(question):
        raise RequestDeadlineExceeded('Истёк общий лимит времени запроса.')

    with TestClient(api) as browser:
        monkeypatch.setattr(indexed, 'ask', expired)
        payload = {'question': 'Как ликвидируется задолженность?'}
        failed = browser.post('/chat/one', json=payload)
        assert failed.status_code == 504
        assert failed.json() == {'code': 'timeout', 'message': 'Истёк общий лимит времени запроса.'}
        assert browser.get('/chat/one').json() == []

        monkeypatch.setattr(indexed, 'ask', ask)
        assert browser.post('/chat/one', json=payload).status_code == 200
        assert len(browser.get('/chat/one').json()) == 1
