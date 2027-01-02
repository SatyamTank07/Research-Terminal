"""Every log line says when it was written and for whom, and holds no key; warnings and errors are saved (real PostgreSQL)."""

import asyncio
import logging
import time
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from app.services.ai_usage import CHAT, AiAccount, calling_agent, charged_to
from app.database import SessionLocal
from app.models import AppLog
from app.services import app_log
from app.services.app_log import LineFormatter, SavedLog, WorkFilter
from app.services.masking import mask_secrets
from app.routers import documents


class Lines(logging.Handler):
    """Keeps the printed form of each line."""

    def __init__(self):
        super().__init__()
        self.lines = []
        self.setFormatter(LineFormatter())
        self.addFilter(WorkFilter())

    def emit(self, record):
        self.lines.append(self.format(record))


class LogCase(unittest.TestCase):
    def setUp(self):
        self.lines = Lines()
        self.logger = logging.getLogger("finance_agent")
        self.logger.addHandler(self.lines)
        self.addCleanup(self.logger.removeHandler, self.lines)


class LogLineTests(LogCase):
    def test_a_line_names_the_time_the_person_the_run_and_the_agent(self):
        account = AiAccount(3, CHAT, "vck_x")
        with charged_to(account), calling_agent("risk_analyst"):
            self.logger.warning("no Item 1A")
        self.assertRegex(self.lines.lines[0], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} WARNING finance_agent "
                                              rf"\[user 3 run {account.turn_id[:8]} risk_analyst\] no Item 1A$")

    def test_a_line_outside_a_run_names_nobody(self):
        self.logger.warning("started")
        self.assertTrue(self.lines.lines[0].endswith("WARNING finance_agent started"))

    def test_runs_at_the_same_time_never_mix(self):
        async def run(user_id):
            def work():
                for _ in range(20):
                    self.logger.warning(f"for {user_id}")
            with charged_to(AiAccount(user_id, CHAT, "vck_x")):
                await asyncio.gather(*(asyncio.to_thread(work) for _ in range(3)))

        async def both():
            await asyncio.gather(run(1), run(2))

        asyncio.run(both())
        self.assertEqual(len(self.lines.lines), 120)
        for line in self.lines.lines:
            self.assertEqual(line.split("[user ")[1][0], line[-1])

    def test_a_failed_upload_is_logged_with_its_run(self):
        account = AiAccount(0, CHAT, "vck_x")  # nobody, so that no run is recorded
        with patch.object(documents, "SECIngestionPipeline", side_effect=ValueError("not a filing")), \
                self.assertRaises(ValueError):
            documents._ingest(account, None, "/tmp/some/ko.htm")
        self.assertIn(f"run {account.turn_id[:8]} ingestion] Could not ingest ko.htm", self.lines.lines[-1])
        self.assertIn("ValueError: not a filing", self.lines.lines[-1])


class MaskingTests(LogCase):
    def test_keys_and_passwords_are_hidden_also_in_the_trace(self):
        try:
            raise RuntimeError("401 for key vck_abcdef123456")
        except RuntimeError:
            self.logger.exception("postgresql+psycopg2://postgres:secret@postgres:5432/db, Bearer abc.def, sk-lf-12345678")
        line = self.lines.lines[0]
        for secret in ("abcdef123456", "secret", "abc.def", "12345678"):
            self.assertNotIn(secret, line)
        self.assertIn("postgres:5432/db", line)

    def test_ordinary_text_stays(self):
        for text in ("risk-adjusted 12:30 at https://example.com/a?b=c", "pk 7", "ask_user@example.com", "task-force-2025"):
            self.assertEqual(mask_secrets(text), text)


class SavedLogTests(unittest.TestCase):
    """Each test logs under a name of its own, by which its lines are found and removed."""

    def setUp(self):
        self.name = f"test-{uuid.uuid4().hex[:12]}"
        self.logger = logging.getLogger(self.name)
        self.db = SessionLocal()
        self.addCleanup(self.db.close)
        self.addCleanup(self._remove)
        self.saved_log = SavedLog()

    def _remove(self):
        self.db.rollback()
        self.db.query(AppLog).filter(AppLog.logger == self.name).delete()
        self.db.commit()

    def lines(self):
        return self.db.query(AppLog).filter(AppLog.logger == self.name).order_by(AppLog.id).all()

    def test_warnings_and_errors_are_saved_with_their_run_and_trace(self):
        self.saved_log.start()
        account = AiAccount(3, CHAT, "vck_x")
        with charged_to(account), calling_agent("financial_auditor"):
            self.logger.info("not saved")
            self.logger.warning("key vck_abcdef123456 \x00 refused")
            try:
                raise ValueError("no revenue")
            except ValueError:
                self.logger.exception("failed")
        self.saved_log.stop()
        warning, error = self.lines()
        self.assertEqual((warning.level, warning.message, warning.trace), ("WARNING", "key ***  refused", None))
        self.assertEqual((error.user_id, error.turn_id, error.agent), (3, account.turn_id, "financial_auditor"))
        self.assertTrue(error.trace.startswith("Traceback") and error.trace.endswith("ValueError: no revenue"))
        self.assertLess(abs(datetime.now(timezone.utc) - error.at), timedelta(minutes=1))

    def test_work_goes_on_at_full_speed_while_the_database_is_down(self):
        printed = Lines()
        logging.getLogger().addHandler(printed)
        self.addCleanup(logging.getLogger().removeHandler, printed)
        with patch.object(app_log, "SessionLocal", side_effect=RuntimeError("database down")):
            self.saved_log.start()
            started = time.monotonic()
            for number in range(app_log.WAITING_LIMIT * 3):
                self.logger.warning("line %s", number)
            self.assertLess(time.monotonic() - started, 5)
            self.saved_log.stop()
        self.assertEqual(sum(self.name in line for line in printed.lines), app_log.WAITING_LIMIT * 3)
        self.assertEqual(self.lines(), [])

    def test_lines_older_than_thirty_days_are_deleted(self):
        now = datetime.now(timezone.utc)
        for days in (29, 31):
            self.db.add(AppLog(at=now - timedelta(days=days), level="ERROR", logger=self.name, message=str(days)))
        self.db.commit()
        app_log.delete_old_logs()
        self.assertEqual([line.message for line in self.lines()], ["29"])


if __name__ == "__main__":
    unittest.main()
