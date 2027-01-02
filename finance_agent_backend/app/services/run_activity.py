"""What every run did: one row per chat message or upload, and one per agent that worked on it, written while it happens.

The chat service and the uploads open a run with `recorded_run`; inside it, `recorded_step` records each agent. Scripts and
evals open none, so nothing is recorded for them. Recording never raises: a run is worth more than its record.
"""

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator, Optional, Union

from app.database import SessionLocal
from app.models import ActivityRun, ActivityStep
from app.services.ai_usage import AiAccount
from app.services.masking import mask_secrets

logger = logging.getLogger("finance_agent.services.run_activity")

RUNNING = "running"
FINISHED = "finished"
FAILED = "failed"
SKIPPED = "skipped"  # a step only: the agent had nothing to work with
STOPPED = "stopped"  # a run only: the person closed the page before the answer
INTERRUPTED = "interrupted"  # the server restarted in the middle

MESSAGE_LIMIT = 1_000  # characters


@dataclass
class _Work:
    """One run or step that is being recorded; `status` stays RUNNING until its end is saved."""

    row: Union[type, Any]
    key: Any
    status: str = RUNNING
    warnings: int = 0


_RUN: ContextVar[Optional[_Work]] = ContextVar("activity_run", default=None)
_STEP: ContextVar[Optional[_Work]] = ContextVar("activity_step", default=None)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _begin(row: Union[ActivityRun, ActivityStep], key: str) -> _Work:
    """Saves a new row; `key` names its primary key. Without a saved row the work goes on unrecorded."""
    saved_key = None
    try:
        with SessionLocal() as db:
            db.add(row)
            db.commit()
            saved_key = getattr(row, key)
    except Exception:
        logger.exception("Could not record the start of a %s", type(row).__name__)
    return _Work(type(row), saved_key)


def _update(work: _Work, **values: Any) -> None:
    if work.key is None:
        return
    try:
        with SessionLocal() as db:
            row = db.get(work.row, work.key)
            if row is not None:
                for name, value in values.items():
                    setattr(row, name, value)
                db.commit()
    except Exception:
        logger.exception("Could not record a change of a %s", work.row.__name__)


def _end(work: _Work, status: str, message: Optional[str] = None) -> None:
    """Saves how the work ended; only the first end counts."""
    if work.status != RUNNING:
        return
    work.status = status
    text = mask_secrets(message).replace("\x00", "")[:MESSAGE_LIMIT] if message else None
    _update(work, status=status, message=text, warnings=work.warnings, finished_at=_now())


def _reason(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


@contextmanager
def recorded_run(account: AiAccount, message_id: Optional[str] = None, file_name: Optional[str] = None) -> Iterator[None]:
    """Records the chat message or upload handled inside the block. What ends without an error counts as finished, unless
    `fail_run` has said otherwise."""
    run = _begin(ActivityRun(turn_id=account.turn_id, user_id=account.user_id, purpose=account.purpose,
                             conversation_id=account.conversation_id, message_id=message_id, file_name=file_name,
                             status=RUNNING, started_at=_now()), "turn_id")
    token = _RUN.set(run)
    try:
        yield
    except (GeneratorExit, asyncio.CancelledError):
        _end(run, STOPPED)
        raise
    except BaseException as error:
        _end(run, FAILED, account.refusal or _reason(error))
        raise
    else:
        _end(run, FINISHED)
    finally:
        try:
            _RUN.reset(token)
        except ValueError:
            pass  # a stream the browser left is closed by another task, which never had this run


def label_run(route: Optional[str] = None, ticker: Optional[str] = None) -> None:
    """Notes the report type and company of the open run, once they are known."""
    run = _RUN.get()
    if run is not None:
        _update(run, route=route, ticker=ticker)


def finish_run() -> None:
    """Called once the answer is saved: a person who closes the page while it is being sent has not stopped the run."""
    run = _RUN.get()
    if run is not None:
        _end(run, FINISHED)


def fail_run(message: str) -> None:
    """For an error that the chat answers in words instead of raising."""
    run = _RUN.get()
    if run is not None:
        _end(run, FAILED, message)


@contextmanager
def recorded_step(agent: str, skips: Union[type, tuple] = ()) -> Iterator[None]:
    """Records the agent that works inside the block, in the open run. An error of the kind `skips` means that the agent
    had nothing to work with."""
    run = _RUN.get()
    if run is None or run.key is None:
        yield
        return
    step = _begin(ActivityStep(turn_id=run.key, agent=agent, status=RUNNING, started_at=_now()), "id")
    token = _STEP.set(step)
    try:
        yield
    except BaseException as error:
        skipped = isinstance(error, skips)
        _end(step, SKIPPED if skipped else FAILED, str(error) if skipped else _reason(error))
        raise
    else:
        _end(step, FINISHED)
    finally:
        _STEP.reset(token)


def record_skipped(agent: str, reason: str) -> None:
    """Records an agent that was never started, because what it needs is missing."""
    run = _RUN.get()
    if run is not None and run.key is not None:
        now = _now()
        _begin(ActivityStep(turn_id=run.key, agent=agent, status=SKIPPED, message=reason[:MESSAGE_LIMIT],
                            started_at=now, finished_at=now), "id")


def count_warning() -> None:
    """Counts a warning or an error that was logged, on the open step, or on the run between steps."""
    work = _STEP.get() or _RUN.get()
    if work is not None:
        work.warnings += 1


def mark_interrupted() -> None:
    """At the start of the app: what still says running was cut off when the last process ended."""
    try:
        with SessionLocal() as db:
            for row in (ActivityRun, ActivityStep):
                db.query(row).filter(row.status == RUNNING).update({"status": INTERRUPTED})
            db.commit()
    except Exception:
        logger.exception("Could not mark the interrupted runs")
