"""The app's log lines: each one says when it was written, and for which person, run and agent.

The person and the run are those of the open AI account (ai_usage.py); a line outside a chat or upload names none.
"""

import logging

from app.services.ai_usage import current_work
from app.services.masking import mask_secrets

LINE = "%(asctime)s %(levelname)s %(name)s%(work)s %(message)s"
SHORT_ID = 8  # characters of the run's id in a printed line: enough to search for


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


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(LineFormatter())
    handler.addFilter(WorkFilter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
