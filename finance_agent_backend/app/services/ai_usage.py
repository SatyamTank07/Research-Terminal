"""Who each AI call is made for, and what it cost.

The chat service and the uploads open an account with `charged_to`; every reply that comes back from the gateway while it
is open is saved as one `ai_calls` row. The gateway states the exact cost in each reply, so no price list is kept here.
The account follows `asyncio.to_thread` by itself; a plain thread must open it again (routers/documents.py).
"""

import json
import logging
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Iterator, Optional

from app.database import SessionLocal
from app.models import AiCall

logger = logging.getLogger("finance_agent.services.ai_usage")

CHAT = "chat"
UPLOAD = "upload"


@dataclass
class AiAccount:
    """The person one chat turn or upload is charged to. `route` and `ticker` are filled in once they are known."""

    user_id: int
    purpose: str
    conversation_id: Optional[str] = None
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    route: Optional[str] = None
    ticker: Optional[str] = None


_ACCOUNT: ContextVar[Optional[AiAccount]] = ContextVar("ai_account", default=None)
_AGENT: ContextVar[Optional[str]] = ContextVar("ai_agent", default=None)


def current_account() -> Optional[AiAccount]:
    return _ACCOUNT.get()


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


def label_turn(route: Optional[str] = None, ticker: Optional[str] = None) -> None:
    """Notes the report type and company of the open account, also on its calls that were made before they were known."""
    account = current_account()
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


def record_reply(response: Any) -> None:
    """Response hook of the gateway's HTTP client: saves one call. Never raises: a paid answer is worth more than its
    record, so a failed save is logged with its cost instead."""
    account = current_account()
    if account is None or response.status_code != 200:
        return  # scripts and evals have no account; a refused call costs nothing
    call: Dict[str, Any] = {}
    try:
        call = read_call(json.loads(response.read()))
        if call["cost_usd"] is None:
            logger.error("The gateway stated no cost for a %s call of user %s", call["model"], account.user_id)
        with SessionLocal() as db:
            db.add(AiCall(
                user_id=account.user_id, purpose=account.purpose, conversation_id=account.conversation_id,
                turn_id=account.turn_id, route=account.route, ticker=account.ticker, agent=_AGENT.get(), **call,
            ))
            db.commit()
    except Exception:
        logger.exception("Could not save an AI call of user %s: %s", account.user_id, call or "unreadable reply")
