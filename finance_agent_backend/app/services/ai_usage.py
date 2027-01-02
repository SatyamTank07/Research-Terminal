"""Who each AI call is made for, and what it cost.

The chat service and the uploads open an account with `charged_to`; while it is open, every call runs on that person's key
(ai_gateway.py) and every call, answered or failed, is saved as one `ai_calls` row. The gateway states the exact cost in each reply, so no price list is kept here.
The account follows `asyncio.to_thread` by itself; a plain thread must open it again (routers/documents.py).
"""

import json
import logging
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterator, Optional, Tuple

from app.database import SessionLocal
from app.models import AiCall
from app.services.ai_texts import keep_texts
from app.services.masking import mask_secrets

logger = logging.getLogger("finance_agent.services.ai_usage")

CHAT = "chat"
UPLOAD = "upload"
TEST = "test"  # a paid eval run, charged to the admin

ERROR_LIMIT = 500  # characters


@dataclass
class AiAccount:
    """The person one chat turn or upload is charged to, and in a chat the message they sent. `route` and `ticker` are filled in once they are known, and
    `refusal` once the gateway has refused the key: the rest of the turn would be refused too."""

    user_id: int
    purpose: str
    api_key: str = field(repr=False)
    is_admin: bool = False
    conversation_id: Optional[str] = None
    message_id: Optional[str] = None
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    route: Optional[str] = None
    ticker: Optional[str] = None
    refusal: Optional[str] = None


class KeyRefused(RuntimeError):
    """The gateway refused the person's key; the message is meant for them."""


CREDIT_USED_UP = "Your credit is used up. Ask the admin to add more."

# Status of a refused call -> what the person reads, and what the admin reads about the key in .env.
REFUSALS = {
    401: ("Your AI key no longer works. Ask the admin to set a new one.", "The AI gateway no longer accepts the key in .env."),
    402: (CREDIT_USED_UP, "The AI gateway has no credit left for the key in .env."),
}


_ACCOUNT: ContextVar[Optional[AiAccount]] = ContextVar("ai_account", default=None)
_AGENT: ContextVar[Optional[str]] = ContextVar("ai_agent", default=None)


_every_call_needs_one = False


def require_accounts(required: bool = True) -> None:
    """In the running app a call without an account is a bug, and would spend the admin's credit: it is refused."""
    global _every_call_needs_one
    _every_call_needs_one = required


def current_account() -> Optional[AiAccount]:
    """The open account; None in scripts and evals. Raises in the running app when none is open."""
    account = _ACCOUNT.get()
    if account is None and _every_call_needs_one:
        raise RuntimeError("An AI call was started without an account to charge it to.")
    return account


def current_work() -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """The person, the run and the agent that the code now running works for; None where there is none."""
    account = _ACCOUNT.get()
    return (account.user_id, account.turn_id, _AGENT.get()) if account else (None, None, _AGENT.get())


@contextmanager
def charged_to(account: AiAccount) -> Iterator[AiAccount]:
    """Charges every AI call made inside the block to this account."""
    token = _ACCOUNT.set(account)
    try:
        yield account
    finally:
        try:
            _ACCOUNT.reset(token)
        except ValueError:
            pass  # a stream the browser left is closed by another task, which never had this account


@contextmanager
def calling_agent(name: str) -> Iterator[None]:
    """Names the agent that the calls inside the block come from."""
    token = _AGENT.set(name)
    try:
        yield
    finally:
        _AGENT.reset(token)


def stop_if_refused() -> None:
    """Ends a turn whose key was refused, instead of letting every later agent fail on the same key."""
    account = _ACCOUNT.get()
    if account is not None and account.refusal:
        raise KeyRefused(account.refusal)


def label_turn(route: Optional[str] = None, ticker: Optional[str] = None) -> None:
    """Notes the report type and company of the open account, also on its calls that were made before they were known."""
    account = _ACCOUNT.get()
    if account is None:
        return
    account.route, account.ticker = route, ticker
    try:
        with SessionLocal() as db:
            db.query(AiCall).filter(AiCall.turn_id == account.turn_id).update({"route": route, "ticker": ticker})
            db.commit()
    except Exception:
        logger.exception("Could not label the AI calls of turn %s", account.turn_id)


def _cost(reply: Dict[str, Any]) -> Optional[Decimal]:
    """Chat replies state the cost in `usage`; decisions and embeddings only in the gateway's own metadata."""
    cost = (reply.get("usage") or {}).get("cost")
    if cost is None:
        metadata = reply.get("provider_metadata") or reply.get("providerMetadata") or {}
        cost = (metadata.get("gateway") or {}).get("cost")
    try:
        return None if cost is None else Decimal(str(cost))
    except InvalidOperation:
        return None


def read_call(reply: Dict[str, Any]) -> Dict[str, Any]:
    """The model, tokens and cost that a gateway reply states; None for what it leaves out."""
    usage = reply.get("usage") or {}
    return {
        "model": str(reply.get("model") or "unknown"),
        "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
        "cost_usd": _cost(reply),
    }


def _model_of(request: Any) -> str:
    try:
        return str(json.loads(request.content)["model"])
    except Exception:
        return "unknown"


def _why(response: Any) -> str:
    """The status of a refused call, with the gateway's own sentence when it gives one."""
    try:
        sentence = json.loads(response.read())["error"]["message"]
    except Exception:
        return f"HTTP {response.status_code}"
    return f"HTTP {response.status_code}: {sentence}"


def _save(account: AiAccount, call: Dict[str, Any], seconds: float, sent: bytes, reply: Optional[Dict[str, Any]] = None) -> None:
    """The cost is saved first and on its own, so that it stays whatever happens to the texts."""
    with SessionLocal() as db:
        row = AiCall(
            user_id=account.user_id, purpose=account.purpose, conversation_id=account.conversation_id,
            turn_id=account.turn_id, route=account.route, ticker=account.ticker, agent=_AGENT.get(),
            duration_ms=round(seconds * 1000), **call,
        )
        db.add(row)
        db.commit()
        call_id = row.id
    if account.message_id is not None:
        keep_texts(call_id, account.message_id, sent, reply)


def _save_failed(account: AiAccount, request: Any, error: str, seconds: float) -> None:
    try:
        error = mask_secrets(error).replace("\x00", "")[:ERROR_LIMIT]
        _save(account, {"model": _model_of(request), "error": error}, seconds, request.content)
    except Exception:
        logger.exception("Could not save a failed AI call of user %s", account.user_id)


def record_no_reply(request: Any, error: Exception, seconds: float) -> None:
    """Saves a call that got no reply at all, such as a timeout. Never raises."""
    account = _ACCOUNT.get()
    if account is not None:
        _save_failed(account, request, f"{type(error).__name__}: {error}", seconds)


def record_reply(response: Any, seconds: float) -> None:
    """Saves one call, answered or refused. Never raises: a paid answer is worth more than its record, so a failed save is
    logged with its cost instead."""
    account = _ACCOUNT.get()
    if account is None:
        return  # scripts and evals
    if response.status_code in REFUSALS:
        for_user, for_admin = REFUSALS[response.status_code]
        account.refusal = for_admin if account.is_admin else for_user
    if response.status_code != 200:
        _save_failed(account, response.request, _why(response), seconds)
        return
    call: Dict[str, Any] = {}
    try:
        reply = json.loads(response.read())
        call = read_call(reply)
        if call["cost_usd"] is None:
            logger.error("The gateway stated no cost for a %s call of user %s", call["model"], account.user_id)
        _save(account, call, seconds, response.request.content, reply)
    except Exception:
        logger.exception("Could not save an AI call of user %s: %s", account.user_id, call or "unreadable reply")
