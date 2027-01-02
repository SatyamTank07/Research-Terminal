"""What every run did: one row per chat message or upload, and one per agent that worked on it, written while it happens.

The chat service and the uploads open a run with `recorded_run`; inside it, `recorded_step` records each agent. Scripts and
evals open none, so nothing is recorded for them. Recording never raises: a run is worth more than its record.
"""

import asyncio
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Union

from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError

from app.database import SessionLocal
from app.models import ActivityRun, ActivityStep, ActivityStepData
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
    message_id: Optional[str] = None  # of a run: the person's message
    result: Union[BaseModel, Dict[str, Any], None] = None  # of a step: what the agent passed on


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
def recorded_run(account: AiAccount, file_name: Optional[str] = None) -> Iterator[None]:
    """Records the chat message or upload handled inside the block. What ends without an error counts as finished, unless
    `fail_run` has said otherwise."""
    run = _begin(ActivityRun(turn_id=account.turn_id, user_id=account.user_id, purpose=account.purpose,
                             conversation_id=account.conversation_id, message_id=account.message_id, file_name=file_name,
                             status=RUNNING, started_at=_now()), "turn_id")
    run.message_id = account.message_id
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


def received(about: str, outputs: Optional[List[str]] = None) -> Dict[str, Any]:
    """What an agent starts from: one line for the reader, and the keys of the other agents' results it was given."""
    return {"about": about, "outputs": outputs or []}


def _keep_data(step: _Work, message_id: Optional[str], given: Optional[Dict[str, Any]]) -> None:
    if step.key is None or message_id is None or given is None:
        return
    try:
        result = json.loads(step.result.model_dump_json()) if isinstance(step.result, BaseModel) else step.result
        with SessionLocal() as db:
            db.add(ActivityStepData(step_id=step.key, message_id=message_id, received=given, result=result))
            db.commit()
    except IntegrityError:
        logger.info("The chat was deleted while it was being answered; what its agents passed on is not kept.")
    except Exception:
        logger.exception("Could not keep what an agent received and passed on")


@contextmanager
def recorded_step(agent: str, skips: Union[type, tuple] = (), given: Optional[Dict[str, Any]] = None) -> Iterator[_Work]:
    """Records the agent that works inside the block, in the open run. An error of the kind `skips` means that the agent
    had nothing to work with. `given` is what it `received`; what it passes on is set as the `result` of the step."""
    run = _RUN.get()
    if run is None or run.key is None:
        yield _Work(ActivityStep, None)
        return
    step = _begin(ActivityStep(turn_id=run.key, agent=agent, status=RUNNING, started_at=_now()), "id")
    token = _STEP.set(step)
    try:
        yield step
    except BaseException as error:
        skipped = isinstance(error, skips)
        _keep_data(step, run.message_id, given)
        _end(step, SKIPPED if skipped else FAILED, str(error) if skipped else _reason(error))
        raise
    else:
        _keep_data(step, run.message_id, given)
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
