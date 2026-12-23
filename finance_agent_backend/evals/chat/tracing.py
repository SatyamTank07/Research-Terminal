"""Sends every paid eval call to Langfuse, so a run's real token use can be read there afterwards.

All calls of one run share one Langfuse session. Kept replies and dry runs send nothing. Without Langfuse keys the
calls run untraced.
"""

from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, TypeVar

from app.services.langfuse_service import langfuse_trace_scope

Reply = TypeVar("Reply")
SESSION_ID = f"chat-evals-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
TAGS = ["evals", "chat"]


def traced(name: str, call: Callable[[Optional[List[Any]]], Reply]) -> Reply:
    """Runs `call(callbacks)` as one named trace. Opened in the thread that makes the call, because Langfuse keeps the
    trace's name and session per thread. A failing call raises its own error once the trace is closed."""
    error: Optional[Exception] = None
    with langfuse_trace_scope(trace_name=f"chat eval: {name}", session_id=SESSION_ID, tags=TAGS) as callback:
        try:
            return call([callback] if callback else None)
        except Exception as e:
            error = e
    raise error


__all__ = ["SESSION_ID", "traced"]
