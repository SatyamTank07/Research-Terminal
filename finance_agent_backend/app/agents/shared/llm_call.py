"""One tool-free LLM completion (temperature 0) used by agent judge, repair and write calls, its JSON variant that
never passes on a cut-off reply, and the parser for the JSON object in a model reply."""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from openai import LengthFinishReasonError

from app.services.ai_gateway import chat_model

logger = logging.getLogger("finance_agent.agents.llm_call")


class UnreadableReply(RuntimeError):
    """The reply was cut off at its length limit, or holds no JSON object."""


def complete_once(
    model_name: str,
    user_prompt: str,
    *,
    system_prompt: Optional[str] = None,
    max_tokens: Optional[int] = None,
    max_retries: int = 5,
    json_mode: bool = False,
    callbacks: Optional[List[Any]] = None,
) -> str:
    """Sends one prompt (optionally after a system prompt) and returns the reply text. A reply cut off at its length
    limit raises in JSON mode only; without it the text comes back as far as it got."""
    return _complete(model_name, user_prompt, system_prompt=system_prompt, max_tokens=max_tokens,
                     max_retries=max_retries, json_mode=json_mode, callbacks=callbacks).content


def complete_json(
    model_name: str,
    user_prompt: str,
    *,
    max_tokens: int,
    system_prompt: Optional[str] = None,
    max_retries: int = 5,
    callbacks: Optional[List[Any]] = None,
) -> str:
    """One completion whose reply holds a whole JSON object. JSON mode can trap a model that starts an invalid value
    (`1,234`): only blanks are allowed next, so it writes blanks up to the limit. An unreadable reply is therefore
    asked for once more without JSON mode; `UnreadableReply` when that one is unreadable too. A failed call raises
    at once (the client has already retried it)."""
    for json_mode in (True, False):
        try:
            message = _complete(model_name, user_prompt, system_prompt=system_prompt, max_tokens=max_tokens,
                                max_retries=max_retries, json_mode=json_mode, callbacks=callbacks)
        except LengthFinishReasonError:
            problem = f"was cut off at {max_tokens} tokens"
        else:
            if message.response_metadata.get("finish_reason") == "length":
                problem = f"was cut off at {max_tokens} tokens"
            elif _read_object(message.content) is None:
                problem = "holds no JSON object"
            else:
                return message.content
        logger.warning(f"{model_name}: the reply {problem} ({'JSON mode' if json_mode else 'plain text'}).")
    raise UnreadableReply(f"The model's reply {problem}, twice.")


def _complete(
    model_name: str,
    user_prompt: str,
    *,
    system_prompt: Optional[str],
    max_tokens: Optional[int],
    max_retries: int,
    json_mode: bool,
    callbacks: Optional[List[Any]],
) -> BaseMessage:
    llm_kwargs: Dict[str, Any] = {"temperature": 0, "max_retries": max_retries}
    if max_tokens is not None:
        llm_kwargs["max_tokens"] = max_tokens
    if json_mode:
        llm_kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    messages: List[BaseMessage] = [SystemMessage(content=system_prompt)] if system_prompt is not None else []
    messages.append(HumanMessage(content=user_prompt))
    config = {"callbacks": callbacks} if callbacks else {}
    return chat_model(model_name, **llm_kwargs).invoke(messages, config=config)


def parse_json_content(raw_content: Any) -> Dict[str, Any]:
    """Parses a JSON object from model output (strips code fences, falls back to the outermost {...}); {} when the
    output holds none."""
    return _read_object(raw_content) or {}


def _read_object(raw_content: Any) -> Optional[Dict[str, Any]]:
    """The JSON object in `raw_content`, or None: an empty object is an answer ("nothing to propose"), no object is not."""
    if isinstance(raw_content, list):
        raw_content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in raw_content
        )
    clean_json = (raw_content or "").strip() if isinstance(raw_content, str) else ""
    if clean_json.startswith("```"):
        lines = clean_json.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        clean_json = "\n".join(lines).strip()

    parsed: Any = None
    if clean_json:
        try:
            parsed = json.loads(clean_json)
        except Exception:
            match = re.search(r"\{.*\}", clean_json, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except Exception:
                    pass
    return parsed if isinstance(parsed, dict) else None


__all__ = ["UnreadableReply", "complete_json", "complete_once", "parse_json_content"]
