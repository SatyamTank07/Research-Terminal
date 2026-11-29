"""Chat and embedding clients for the Vercel AI Gateway, an OpenAI-compatible endpoint that serves every provider's
models under `provider/model` ids (e.g. `openai/gpt-4o-mini`)."""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

API_KEY_ENV = "VERCEL_AI_GATEWAY_API_KEY"
BASE_URL_ENV = "AI_GATEWAY_BASE_URL"
DEFAULT_BASE_URL = "https://ai-gateway.vercel.sh/v1"

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
# 1536 dimensions: must match the pgvector `embedding` column, so a different model means re-ingesting every filing.
EMBEDDING_MODEL = "openai/text-embedding-3-small"


def gateway_api_key() -> str:
    """The gateway key from the environment ('' when unset)."""
    return os.getenv(API_KEY_ENV, "")


def _gateway_kwargs() -> dict:
    load_dotenv(override=True)
    return {"base_url": os.getenv(BASE_URL_ENV, DEFAULT_BASE_URL), "api_key": gateway_api_key()}


def chat_model(model: str, **kwargs: Any) -> ChatOpenAI:
    """A chat model served by the gateway; `kwargs` are ChatOpenAI options (temperature, max_tokens, ...)."""
    return ChatOpenAI(model=model, **_gateway_kwargs(), **kwargs)


def embeddings(model: str = EMBEDDING_MODEL) -> OpenAIEmbeddings:
    """An embeddings client served by the gateway. Texts are sent as strings: the client's default splits them into
    tiktoken token ids, which only the OpenAI API itself accepts."""
    return OpenAIEmbeddings(model=model, check_embedding_ctx_length=False, **_gateway_kwargs())
