"""Every log line says when it was written and for whom, and holds no key."""

import asyncio
import logging
import unittest
from unittest.mock import patch

from app.services.ai_usage import CHAT, AiAccount, calling_agent, charged_to
from app.services.app_log import LineFormatter, WorkFilter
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
        account = AiAccount(3, CHAT, "vck_x")
        with patch.object(documents, "SECIngestionPipeline", side_effect=ValueError("not a filing")), \
                self.assertRaises(ValueError):
            documents._ingest(account, None, "/tmp/some/ko.htm")
        self.assertIn(f"run {account.turn_id[:8]} ingestion] Could not ingest ko.htm", self.lines.lines[0])
        self.assertIn("ValueError: not a filing", self.lines.lines[0])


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


if __name__ == "__main__":
    unittest.main()
