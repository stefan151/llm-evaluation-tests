import pytest

from llm_evaluation.settings import SETTING_NAMES, load_model_settings


@pytest.fixture(autouse=True)
def clear_model_environment(monkeypatch):
    for name in SETTING_NAMES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.replace("AI_", "OPENAI_", 1), raising=False)


def test_model_settings_need_a_model_and_key():
    with pytest.raises(ValueError, match="AI_MODEL, AI_API_KEY"):
        load_model_settings()


def test_legacy_settings_are_supported(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "example-model")
    monkeypatch.setenv("OPENAI_API_KEY", "example-key")
    settings = load_model_settings()
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.model == "example-model"
    assert "example-key" not in repr(settings)


def test_direct_settings_take_precedence_as_a_group(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
    monkeypatch.setenv("AI_MODEL", "example-model")
    with pytest.raises(ValueError, match="Set AI_API_KEY"):
        load_model_settings()


@pytest.mark.parametrize("value", ["NaN", "-1", "unknown"])
def test_invalid_explicit_token_prices(monkeypatch, value):
    monkeypatch.setenv("AI_MODEL", "example-model")
    monkeypatch.setenv("AI_API_KEY", "example-key")
    monkeypatch.setenv("AI_INPUT_USD_PER_MILLION", value)
    with pytest.raises(ValueError, match="AI_INPUT_USD_PER_MILLION"):
        load_model_settings()
