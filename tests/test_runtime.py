import json
import time
from dataclasses import replace
from io import StringIO
import httpx
import pytest
from intem.config import Settings
from intem.llm import LLM
from intem.models import Question
from intem.progress import Progress, cli_deadline
from intem.runtime import (CURRENT_BUDGET, request_budget, RequestDeadlineExceeded,
                           ProviderTimedOut, CallBudgetExceeded)


def test_budget_expires_and_context_is_restored():
    with request_budget(.01, 1) as budget:
        budget.started -= 1
        with pytest.raises(RequestDeadlineExceeded):
            budget.remaining()
    assert CURRENT_BUDGET.get() is None


def test_expired_request_never_calls_a_node(app):
    app.settings = replace(app.settings, request_timeout=.001)
    def slow_load(state):
        time.sleep(.01)
        return {'profile': {}, 'history': [], 'trace': []}
    app.memory.load = slow_load
    # Скомпилированный граф хранит прежний обработчик.
    with request_budget(.001, 2):
        with pytest.raises(RequestDeadlineExceeded):
            app.observed('memory_load', slow_load)({'trace': []})
    with app.store.connect() as db:
        assert db.execute('SELECT count(*) FROM runs').fetchone()[0] == 0


def test_call_limit_is_enforced_before_another_request(monkeypatch):
    original = httpx.Client
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': '{}'}}]})
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: original(transport=httpx.MockTransport(handler)))
    llm = LLM(Settings(model='test-model', api_key='test-key'))
    with request_budget(10, 1):
        llm.chat([])
        with pytest.raises(CallBudgetExceeded):
            llm.chat([])
    assert len(requests) == 1


def test_gpt5_latency_options_and_network_timeout(monkeypatch):
    original = httpx.Client
    timeouts = []
    def handler(request):
        body = json.loads(request.content)
        assert body['reasoning_effort'] == 'low'
        assert body['max_completion_tokens'] == 5000
        raise httpx.ReadTimeout('sensitive upstream detail', request=request)
    def client(**kwargs):
        timeouts.append(kwargs['timeout'])
        return original(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, 'Client', client)
    with request_budget(2, 10):
        with pytest.raises(ProviderTimedOut) as caught:
            LLM(Settings(model='gpt-5-mini', api_key='test-key')).chat([])
    assert 0 < timeouts[0] <= 2
    assert 'sensitive' not in str(caught.value)


def test_progress_heartbeat_and_stderr_separation(indexed):
    output = StringIO()
    with Progress(stream=output, interval=.01) as progress:
        result = indexed.ask(Question(question='Как ликвидируется задолженность?'), on_progress=progress)
        time.sleep(.02)
    assert not result['refused']
    assert 'Планирование поиска' in output.getvalue()
    assert 'Проверка фактов' in output.getvalue()
    assert 'Ожидание:' in output.getvalue()
    assert result['timings']


def test_posix_cli_deadline_interrupts_inflight_work():
    import signal
    if not hasattr(signal, 'setitimer'):
        pytest.skip('POSIX only')
    before = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    with pytest.raises(RequestDeadlineExceeded):
        with cli_deadline(.03):
            time.sleep(.2)
    assert time.monotonic() - started < .2
    assert signal.getsignal(signal.SIGALRM) == before
