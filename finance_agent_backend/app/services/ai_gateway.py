"""Chat, embedding and decision clients for the Vercel AI Gateway, an OpenAI-compatible endpoint that serves every
provider's models under `provider/model` ids (e.g. `openai/gpt-4o-mini`).

Decision models (`typesafe-ai/jev-1.14.0`, `openai/gpt-6-luna-decisions`, ...) are not chat models: they answer typed
questions about one shared input through `POST /v1/decisions`, the OpenAI Decisions API shapes. A choice question sends
`{"type": "choice", "name", "instructions", "choices": [{"value", "description"}]}` (1-255 choices); each answer comes back
in question order as `{"type": "choice", "name", "choice", "confidence", "probabilities": [{"value", "probability"}]}`,
or `{"type": "refusal", "name"}` when the model declines. No per-call question limit is documented.
"""

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

import openai
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

from app.config import settings
from app.services import ai_usage
from app.services.masking import mask_secrets

API_KEY_ENV = "VERCEL_AI_GATEWAY_API_KEY"
BASE_URL_ENV = "AI_GATEWAY_BASE_URL"
DEFAULT_BASE_URL = "https://ai-gateway.vercel.sh/v1"

DEFAULT_CHAT_MODEL = "openai/gpt-4o-mini"
# 1536 dimensions: must match the pgvector `embedding` column, so a different model means re-ingesting every filing.
EMBEDDING_MODEL = "openai/text-embedding-3-small"
# DeepSeek thinks by default: it then ignores temperature 0, and the hidden tokens are billed as output.
THINKING_OFF_PROVIDERS = ("deepseek/",)


def env_api_key() -> str:
    """The admin's gateway key from the environment ('' when unset)."""
    return os.getenv(API_KEY_ENV, "")


def gateway_api_key() -> str:
    """The key of the person the current work is charged to; the key from the environment for scripts and evals."""
    account = ai_usage.current_account()
    return account.api_key if account else env_api_key()


class RecordingClient(openai.DefaultHttpxClient):
    """Records every request it sends, retries and timeouts included."""

    def send(self, request: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        try:
            response = super().send(request, **kwargs)
        except Exception as error:
            ai_usage.record_no_reply(request, error, time.monotonic() - started)
            raise
        ai_usage.record_reply(response, time.monotonic() - started)
        return response


@lru_cache(maxsize=1)
def http_client() -> RecordingClient:
    """The one HTTP client behind every gateway call, so that none goes unrecorded. It holds no key."""
    return RecordingClient()


def _gateway_kwargs() -> dict:
    if not settings.LOCAL_MODE:
        load_dotenv(override=True)
    return {"base_url": os.getenv(BASE_URL_ENV, DEFAULT_BASE_URL), "api_key": gateway_api_key()}


def chat_model(model: str, **kwargs: Any) -> ChatOpenAI:
    """A chat model served by the gateway; `kwargs` are ChatOpenAI options (temperature, max_tokens, ...). Thinking is
    switched off for `THINKING_OFF_PROVIDERS`, unless the caller passes its own `extra_body`."""
    if model.startswith(THINKING_OFF_PROVIDERS):
        kwargs.setdefault("extra_body", {"reasoning": {"enabled": False}})
    return ChatOpenAI(model=model, http_client=http_client(), **_gateway_kwargs(), **kwargs)


def embeddings(model: str = EMBEDDING_MODEL) -> OpenAIEmbeddings:
    """An embeddings client served by the gateway. Texts are sent as strings: the client's default splits them into
    tiktoken token ids, which only the OpenAI API itself accepts."""
    return OpenAIEmbeddings(model=model, check_embedding_ctx_length=False, http_client=http_client(),
                            **_gateway_kwargs())


DECISION_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class ChoiceQuestion:
    """One choice question: `options` are (option id, text the model reads), in the order shown."""

    id: str
    prompt: str
    options: Tuple[Tuple[str, str], ...]


@dataclass(frozen=True)
class ChoiceAnswer:
    """The model's probability per option id (unknown ids dropped) and its chosen option (None when not an option)."""

    question_id: str
    probabilities: Dict[str, float]
    top: Optional[str]


class DecisionError(RuntimeError):
    """The decision call failed, timed out or its response could not be read."""


class DecisionClient(Protocol):
    def __call__(self, model: str, shared_text: str, questions: Sequence[ChoiceQuestion], *,
                 cache_dir: Optional[Path] = None) -> Dict[str, ChoiceAnswer]: ...


def _request(questions: Sequence[ChoiceQuestion]) -> list:
    return [{"type": "choice", "name": q.id, "instructions": q.prompt,
             "choices": [{"value": option_id, "description": text} for option_id, text in q.options]}
            for q in questions]


def _read(payload: dict, questions: Sequence[ChoiceQuestion]) -> Dict[str, ChoiceAnswer]:
    known = {q.id: {option_id for option_id, _ in q.options} for q in questions}
    answers = payload.get("answers")
    if not isinstance(answers, list):
        raise DecisionError("decision response has no answers list")
    out: Dict[str, ChoiceAnswer] = {}
    try:
        for answer in answers:
            name = answer.get("name")
            if answer.get("type") != "choice" or name not in known:
                continue
            options = known[name]
            probabilities = {str(p["value"]): float(p["probability"]) for p in answer.get("probabilities") or []
                             if str(p["value"]) in options}
            top = str(answer.get("choice")) if str(answer.get("choice")) in options else None
            out[name] = ChoiceAnswer(name, probabilities, top)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise DecisionError(f"decision response could not be read: {type(exc).__name__}") from exc
    return out


def _cache_file(cache_dir: Path, model: str, shared_text: str, questions: list) -> Path:
    digest = hashlib.sha256(json.dumps([model, shared_text, questions], sort_keys=True).encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.json"


def _safe(message: str) -> str:
    key = gateway_api_key()
    return mask_secrets(message.replace(key, "***") if key else message)


def evaluate_choices(model: str, shared_text: str, questions: Sequence[ChoiceQuestion], *,
                     cache_dir: Optional[Path] = None, timeout: float = DECISION_TIMEOUT_SECONDS
                     ) -> Dict[str, ChoiceAnswer]:
    """Asks `questions` about `shared_text` in one decision call. Returns question id -> answer; a question the model
    refused or did not answer is absent. With `cache_dir` (evals only) the answers are kept on disk, keyed by the model,
    the text and the questions, so a repeat call makes no request. Raises `DecisionError` on any failure."""
    request = _request(questions)
    cached = _cache_file(cache_dir, model, shared_text, request) if cache_dir else None
    if cached and cached.exists():
        stored = json.loads(cached.read_text(encoding="utf-8"))
        return {name: ChoiceAnswer(**answer) for name, answer in stored.items()}
    try:
        client = OpenAI(**_gateway_kwargs(), http_client=http_client(), timeout=timeout, max_retries=2)
        response = client.decisions.create(model=model, input=shared_text, questions=request)
        payload = response.model_dump() if hasattr(response, "model_dump") else dict(response)
    except openai.OpenAIError as exc:
        raise DecisionError(_safe(f"decision call failed: {type(exc).__name__}: {exc}")) from exc
    answers = _read(payload, questions)
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({name: asdict(a) for name, a in answers.items()}), encoding="utf-8")
    return answers
