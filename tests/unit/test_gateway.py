import pytest

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.gateway import llm

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_defaults_are_local_and_free():
    s = get_settings()
    assert s.llm_provider == "ollama"
    assert s.llm_temperature == 0


def test_unknown_provider_lists_registered_ones(monkeypatch):
    monkeypatch.setenv("QAP_LLM_PROVIDER", "nope")
    with pytest.raises(ConfigurationError, match="Registered: .*ollama"):
        llm.get_chat_model()


def test_judge_falls_back_to_app_model(monkeypatch):
    monkeypatch.setenv("QAP_LLM_MODEL", "app-model")
    assert llm._chat_spec("judge").model == "app-model"


def test_judge_can_be_a_different_model_and_is_deterministic(monkeypatch):
    monkeypatch.setenv("QAP_LLM_TEMPERATURE", "0.7")
    monkeypatch.setenv("QAP_JUDGE_MODEL", "strong-judge")
    spec = llm._chat_spec("judge")
    assert spec.model == "strong-judge"
    assert spec.temperature == 0.0


def test_new_provider_needs_only_one_registered_function(monkeypatch):
    seen = {}

    def fake_builder(spec):
        seen["spec"] = spec
        return "fake-model"

    monkeypatch.setitem(llm._CHAT, "fake", fake_builder)
    monkeypatch.setenv("QAP_LLM_PROVIDER", "fake")
    monkeypatch.setenv("QAP_LLM_MODEL", "x1")

    assert llm.get_chat_model() == "fake-model"
    assert seen["spec"].model == "x1"


def test_invalid_temperature_fails_fast(monkeypatch):
    monkeypatch.setenv("QAP_LLM_TEMPERATURE", "abc")
    with pytest.raises(Exception, match="temperature"):
        get_settings()
