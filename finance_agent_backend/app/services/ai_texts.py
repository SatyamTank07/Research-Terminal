"""The prompt and the reply of each AI call in a chat, for the admin who looks into a run.

They belong to the person's message: they go when its chat is deleted or cleared, and after `KEPT_DAYS` at the latest. The
filing texts that an upload sends are not kept: they are in the document store already.
"""

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.exc import IntegrityError

from app.database import SessionLocal
from app.models import AiCallText
from app.services.masking import mask_secrets

logger = logging.getLogger("finance_agent.services.ai_texts")

KEPT_DAYS = 30


def _as_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def _content(content: Any) -> str:
    """A message's content is one text, or a list of parts."""
    if isinstance(content, list):
        return "\n".join(part["text"] if isinstance(part, dict) and "text" in part else _as_json(part) for part in content)
    return content or ""


def prompt_text(sent: Dict[str, Any]) -> str:
    """Everything the model read, each part under its name."""
    if "messages" in sent:
        parts = [(message.get("role", "message"), _content(message.get("content"))) for message in sent["messages"]]
    else:  # a decision or an embedding
        given = sent.get("input")
        parts = [("input", "\n\n".join(given) if isinstance(given, list) and all(isinstance(t, str) for t in given)
                  else given if isinstance(given, str) else _as_json(given))]
    parts += [(name.replace("_", " "), _as_json(sent[name])) for name in ("questions", "response_format", "tools") if sent.get(name)]
    return "\n\n".join(f"[{name}]\n{text}" for name, text in parts)


def reply_text(reply: Dict[str, Any]) -> Optional[str]:
    """What the model answered; None for an embedding, whose reply is only numbers."""
    if "answers" in reply:
        return _as_json(reply["answers"])
    texts: List[str] = []
    for choice in reply.get("choices") or []:
        message = choice.get("message") or {}
        texts += [_content(message.get("content")) or message.get("refusal") or ""]
        texts += [_content((call.get("function") or {}).get("arguments")) for call in message.get("tool_calls") or []]
    return "\n\n".join(text for text in texts if text) if "choices" in reply else None


def _stored(text: Optional[str]) -> Optional[str]:
    return None if text is None else mask_secrets(text).replace("\x00", "")  # PostgreSQL text cannot hold a NUL


def keep_texts(call_id: str, message_id: str, sent: bytes, reply: Optional[Dict[str, Any]]) -> None:
    """Saves what one call sent and got back; `reply` is None when it failed. Never raises."""
    try:
        with SessionLocal() as db:
            db.add(AiCallText(call_id=call_id, message_id=message_id, prompt=_stored(prompt_text(json.loads(sent))),
                              reply=_stored(reply_text(reply)) if reply else None, created_at=datetime.now(timezone.utc)))
            db.commit()
    except IntegrityError:
        logger.info("The chat was deleted while it was being answered; the texts of its AI call are not kept.")
    except Exception:
        logger.exception("Could not keep the texts of AI call %s", call_id)


def delete_old_texts() -> None:
    with SessionLocal() as db:
        db.query(AiCallText).filter(AiCallText.created_at < datetime.now(timezone.utc) - timedelta(days=KEPT_DAYS)).delete()
        db.commit()
