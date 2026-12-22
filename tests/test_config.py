import os
import pytest
from intem.config import Settings, load_local_env


@pytest.fixture
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("INTEM_"):
            monkeypatch.delenv(key)


def test_genapi_env_configuration(tmp_path, clean_env):
    path = tmp_path / ".env"
    path.write_text('INTEM_LLM_BASE_URL=https://proxy.gen-api.ru/v1\nINTEM_LLM_MODEL=gpt-5-nano\nINTEM_LLM_API_KEY=test-secret\n')
    settings = Settings.from_env(env_file=path)
    assert settings.model == "gpt-5-nano"
    assert settings.base_url == "https://proxy.gen-api.ru/v1"
    assert settings.api_key == "test-secret"
    assert "test-secret" not in repr(settings)


def test_shell_overrides_local_env_without_expansion(tmp_path, clean_env, monkeypatch):
    path = tmp_path / ".env"
    path.write_text('INTEM_LLM_MODEL="gpt-5-nano"\nINTEM_LLM_API_KEY=$(must-not-execute)\n')
    monkeypatch.setenv("INTEM_LLM_MODEL", "environment-model")
    settings = Settings.from_env(env_file=path)
    assert settings.model == "environment-model"
    assert settings.api_key == "$(must-not-execute)"


def test_invalid_file_error_does_not_echo_contents(tmp_path, clean_env):
    path = tmp_path / ".env"
    path.write_text('NOT_CONFIG=this-value-is-secret\n')
    with pytest.raises(ValueError) as caught:
        load_local_env(path)
    assert "this-value-is-secret" not in str(caught.value)
