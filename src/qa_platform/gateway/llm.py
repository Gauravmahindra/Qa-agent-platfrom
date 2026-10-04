"""Model gateway: the ONLY place that knows about LLM vendors.

Application code calls get_chat_model() / get_embeddings(). To support a new
provider, write one builder function and decorate it. Nothing else changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from qa_platform.core.errors import ConfigurationError
from qa_platform.core.settings import get_settings
from qa_platform.observability.langchain_handler import get_trace_handler

Role = Literal["app", "judge"]


@dataclass(frozen=True)
class ChatSpec:
    provider: str
    model: str
    temperature: float
    timeout_s: float


@dataclass(frozen=True)
class EmbeddingSpec:
    provider: str
    model: str


ChatBuilder = Callable[[ChatSpec], BaseChatModel]
EmbeddingBuilder = Callable[[EmbeddingSpec], Embeddings]

_CHAT: dict[str, ChatBuilder] = {}
_EMBED: dict[str, EmbeddingBuilder] = {}


def register_chat(name: str) -> Callable[[ChatBuilder], ChatBuilder]:
    def decorator(fn: ChatBuilder) -> ChatBuilder:
        _CHAT[name.lower()] = fn
        return fn

    return decorator


def register_embeddings(name: str) -> Callable[[EmbeddingBuilder], EmbeddingBuilder]:
    def decorator(fn: EmbeddingBuilder) -> EmbeddingBuilder:
        _EMBED[name.lower()] = fn
        return fn

    return decorator


# ---------------------------------------------------------------- adapters
@register_chat("ollama")
def _ollama_chat(spec: ChatSpec) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=spec.model,
        base_url=get_settings().ollama_base_url,
        temperature=spec.temperature,
        num_ctx=get_settings().llm_num_ctx,
        client_kwargs={"timeout": spec.timeout_s},
    )


@register_chat("openai_compatible")
def _openai_compatible_chat(spec: ChatSpec) -> BaseChatModel:
    """Any server speaking the OpenAI API: vLLM, LM Studio, llama.cpp, or OpenAI itself."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        raise ConfigurationError(
            "Install the extra first: pip install -e '.[openai-compatible]'"
        ) from None
    s = get_settings()
    if not s.openai_compatible_base_url:
        raise ConfigurationError("QAP_OPENAI_COMPATIBLE_BASE_URL is not set.")
    return ChatOpenAI(
        model=spec.model,
        base_url=s.openai_compatible_base_url,
        api_key=s.openai_compatible_api_key,
        temperature=spec.temperature,
        timeout=spec.timeout_s,
    )


@register_embeddings("ollama")
def _ollama_embeddings(spec: EmbeddingSpec) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=spec.model, base_url=get_settings().ollama_base_url)


# ------------------------------------------------------------------ public API
def _chat_spec(role: Role) -> ChatSpec:
    s = get_settings()
    if role == "judge":  # judge falls back to the app model; always temperature 0
        return ChatSpec(
            provider=s.judge_provider or s.llm_provider,
            model=s.judge_model or s.llm_model,
            temperature=0.0,
            timeout_s=s.llm_timeout_s,
        )
    return ChatSpec(s.llm_provider, s.llm_model, s.llm_temperature, s.llm_timeout_s)


def _with_tracing(model: BaseChatModel) -> BaseChatModel:
    if get_settings().tracing_enabled and isinstance(model, BaseChatModel):
        existing = model.callbacks if isinstance(model.callbacks, list) else []
        model.callbacks = [*existing, get_trace_handler()]
    return model


def get_chat_model(role: Role = "app") -> BaseChatModel:
    spec = _chat_spec(role)
    builder = _CHAT.get(spec.provider.lower())
    if builder is None:
        raise ConfigurationError(
            f"Unknown LLM provider '{spec.provider}'. Registered: {sorted(_CHAT)}."
        )
    return _with_tracing(builder(spec))


def get_embeddings() -> Embeddings:
    s = get_settings()
    spec = EmbeddingSpec(s.embedding_provider, s.embedding_model)
    builder = _EMBED.get(spec.provider.lower())
    if builder is None:
        raise ConfigurationError(
            f"Unknown embedding provider '{spec.provider}'. Registered: {sorted(_EMBED)}."
        )
    return builder(spec)
