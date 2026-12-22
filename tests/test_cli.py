import json
import time
import pytest
from intem.cli import main
from intem.config import Settings


def test_cli_json_remains_valid_with_progress(indexed, monkeypatch, capsys):
    monkeypatch.setattr('intem.cli.Application', lambda: indexed)
    monkeypatch.setattr('sys.argv', ['intem', 'ask', 'Как ликвидируется задолженность?', '--json'])
    main()
    captured = capsys.readouterr()
    assert not json.loads(captured.out)['refused']
    assert 'Планирование поиска' in captured.err


def test_quiet_hides_progress(indexed, monkeypatch, capsys):
    monkeypatch.setattr('intem.cli.Application', lambda: indexed)
    monkeypatch.setattr('sys.argv', ['intem', 'ask', 'Как ликвидируется задолженность?', '--quiet'])
    main()
    captured = capsys.readouterr()
    assert captured.out and not captured.err


def test_cli_timeout_is_a_clean_error(monkeypatch, capsys):
    import signal
    if not hasattr(signal, 'setitimer'):
        pytest.skip('POSIX only')
    class SleepingApplication:
        settings = Settings()
        def ask(self, *args, **kwargs):
            time.sleep(.2)
            raise AssertionError('Deadline did not interrupt the request')
    monkeypatch.setattr('intem.cli.Application', SleepingApplication)
    monkeypatch.setattr('sys.argv', ['intem', 'ask', 'Как ликвидируется задолженность?', '--timeout', '.03'])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert 'лимит' in captured.err
    assert 'Traceback' not in captured.err
