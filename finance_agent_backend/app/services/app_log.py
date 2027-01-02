"""The app's log lines: each one says when it was written, and for which person, run and agent.

The person and the run are those of the open AI account (ai_usage.py); a line outside a chat or upload names none.
Every line goes to the container's output. In the running app, warnings and errors are also saved in `app_logs`, by a
thread of its own: a slow or missing database never holds up or breaks the work that logs.
"""

import logging
import queue
import threading
import time
from logging.handlers import RotatingFileHandler
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from app.database import SessionLocal
from app.models import AppLog
from app.services.ai_texts import delete_old_texts
from app.services.ai_usage import current_work
from app.services.masking import mask_secrets
from app.services.run_activity import count_warning

LINE = "%(asctime)s %(levelname)s %(name)s%(work)s %(message)s"
SHORT_ID = 8  # characters of the run's id in a printed line: enough to search for
KEPT_DAYS = 30
MESSAGE_LIMIT, TRACE_LIMIT = 4_000, 20_000  # characters
WAITING_LIMIT = 1_000  # lines waiting to be saved; more are only printed
BATCH = 100
LOG_FILE_BYTES = 5_000_000

logger = logging.getLogger("finance_agent.services.app_log")


class WorkFilter(logging.Filter):
    """Notes on each record the person, run and agent it belongs to. It runs in the thread that wrote the line, the only
    place that knows them."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.user_id, record.turn_id, record.agent = current_work()
        return True


class LineFormatter(logging.Formatter):
    """One printed line, without keys or passwords."""

    def __init__(self) -> None:
        super().__init__(LINE)

    def format(self, record: logging.LogRecord) -> str:
        turn_id = getattr(record, "turn_id", None)
        parts = [f"user {record.user_id}", f"run {turn_id[:SHORT_ID]}", record.agent] if turn_id else []
        record.work = f" [{' '.join(part for part in parts if part)}]" if parts else ""
        return mask_secrets(super().format(record))


def configure_logging(file: str = "") -> None:
    """To the program's output, or to `file` in the local app, whose output is a person's terminal."""
    handler = RotatingFileHandler(file, maxBytes=LOG_FILE_BYTES, backupCount=2, encoding="utf-8") if file else logging.StreamHandler()
    handler.setFormatter(LineFormatter())
    handler.addFilter(WorkFilter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def _stored(text: str) -> str:
    return mask_secrets(text).replace("\x00", "")  # PostgreSQL text cannot hold a NUL


class SavedLog(logging.Handler):
    """Saves warnings and errors, and deletes the ones older than `KEPT_DAYS` at the start and then once a day; the
    old texts of AI calls go at the same time."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.addFilter(WorkFilter())
        self._waiting: "queue.Queue[Optional[AppLog]]" = queue.Queue(WAITING_LIMIT)
        self._thread = threading.Thread(target=self._save_all, name="saved-log", daemon=True)

    def emit(self, record: logging.LogRecord) -> None:
        if threading.current_thread() is self._thread:
            return  # a failed save logs too, and would be saved again and again
        count_warning()
        try:
            trace = logging.Formatter().formatException(record.exc_info) if record.exc_info else None
            self._waiting.put_nowait(AppLog(
                at=datetime.fromtimestamp(record.created, timezone.utc), level=record.levelname, logger=record.name[:120],
                message=_stored(record.getMessage())[:MESSAGE_LIMIT],
                trace=_stored(trace)[-TRACE_LIMIT:] if trace else None,  # the end names the error
                user_id=record.user_id, turn_id=record.turn_id, agent=record.agent,
            ))
        except queue.Full:
            pass  # printed all the same
        except Exception:
            self.handleError(record)

    def start(self) -> None:
        for name in LOGGERS:
            logging.getLogger(name).addHandler(self)
        self._thread.start()

    def stop(self) -> None:
        """Saves what is still waiting, for a few seconds at most."""
        for name in LOGGERS:
            logging.getLogger(name).removeHandler(self)
        try:
            self._waiting.put(None, timeout=1)
        except queue.Full:
            return
        self._thread.join(timeout=5)

    def _save_all(self) -> None:
        next_cleanup = 0.0
        stopping = False
        while not stopping:
            if time.monotonic() >= next_cleanup:
                _try(delete_old_logs)
                _try(delete_old_texts)
                next_cleanup = time.monotonic() + 24 * 3600
            try:
                lines = [self._waiting.get(timeout=3600)]
            except queue.Empty:
                continue
            while len(lines) < BATCH and not self._waiting.empty():
                lines.append(self._waiting.get_nowait())
            stopping = None in lines
            _try(_save, [line for line in lines if line is not None])


# Uvicorn keeps its lines to itself; its error logger has the trace of every request that crashed.
LOGGERS = ("", "uvicorn.error")


def _try(work, *args) -> None:
    try:
        work(*args)
    except Exception as error:
        logger.error("The saved log could not be written or cleaned up: %s", type(error).__name__)


def _save(lines: List[AppLog]) -> None:
    with SessionLocal() as db:
        db.add_all(lines)
        db.commit()


def delete_old_logs() -> None:
    with SessionLocal() as db:
        db.query(AppLog).filter(AppLog.at < datetime.now(timezone.utc) - timedelta(days=KEPT_DAYS)).delete()
        db.commit()
