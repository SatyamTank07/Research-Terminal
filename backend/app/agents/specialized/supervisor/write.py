"""The Supervisor's write step: a general finance question gets a labelled answer that is about no company.

It is the one reply that rests on the model's own knowledge, so code always adds the label. The call never sees an
earlier report, because its figures would then be repeated under a "general knowledge" label.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.agents.shared.prompts import render_prompt

logger = logging.getLogger("finance_agent.agents.supervisor")

GENERAL_LABEL = "_General knowledge, not from a filing._"
GENERAL_FAILED_REPLY = "I could not write an answer just now; please ask again."
MAX_EARLIER_QUESTIONS = 3
MAX_QUESTION_CHARS = 400


def write_general_answer(
    question: str, messages: Optional[Sequence[Dict[str, Any]]], complete: Callable[[str], str],
) -> str:
    """The labelled answer, or a plain failure message; `messages` is the chat so far, ending with the question."""
    prompt = render_prompt(
        "supervisor", "write.j2", question=question.strip(), earlier_questions=_earlier_questions(messages),
    )
    try:
        answer = (complete(prompt) or "").strip()
    except Exception as e:
        logger.warning(f"General answer call failed: {e!r}")
        answer = ""
    return f"{answer}\n\n{GENERAL_LABEL}" if answer else GENERAL_FAILED_REPLY


def _earlier_questions(messages: Optional[Sequence[Dict[str, Any]]]) -> List[str]:
    """The user's own last messages, so "explain that more simply" has something to refer to."""
    asked = [str(m.get("content") or "").strip() for m in list(messages or [])[:-1] if m.get("role") == "user"]
    return [text[:MAX_QUESTION_CHARS] for text in asked if text][-MAX_EARLIER_QUESTIONS:]


__all__ = ["GENERAL_FAILED_REPLY", "GENERAL_LABEL", "write_general_answer"]
