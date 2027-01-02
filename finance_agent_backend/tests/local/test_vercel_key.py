"""The key is checked with Vercel before it is kept, and only its owner can read it."""

import os
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx

from app.local import vercel_key
from app.local.errors import LocalAppError

GOOD, BAD = "vck_a_good_key_0123456789", "vck_a_wrong_key_0123456789"


def _vercel(url, headers, timeout):
    """Vercel's answers: 401 for a key it does not know."""
    if headers["Authorization"] == f"Bearer {GOOD}":
        return httpx.Response(200, json={"balance": "4.5", "total_used": "1"})
    return httpx.Response(401, json={"error": {"type": "authentication_error"}})


class VercelKeyTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.folder = Path(home.name)

    def _ask(self, *typed: str) -> tuple[str, str]:
        """(the key, what the person read) after typing these answers."""
        answers, shown = iter(typed), StringIO()
        with patch.object(vercel_key.httpx, "get", _vercel), redirect_stdout(shown):
            return vercel_key.ask_for_key(self.folder, ask=lambda _: next(answers)), shown.getvalue()

    def test_it_asks_until_vercel_accepts_a_key_and_keeps_that_one(self):
        key, shown = self._ask(BAD, "sk-other", "vck_two words", f"  {GOOD}\n")
        self.assertEqual((key, vercel_key.read_key(self.folder)), (GOOD, GOOD))
        self.assertIn("did not accept", shown)
        self.assertIn("$4.50", shown)
        self.assertNotIn(GOOD, shown)

    def test_no_working_key_saves_nothing(self):
        with self.assertRaises(LocalAppError):
            self._ask(*[BAD] * vercel_key.TRIES)
        self.assertIsNone(vercel_key.read_key(self.folder))

    @unittest.skipIf(os.name == "nt", "Windows has no such file modes")
    def test_only_the_owner_can_read_the_file_also_after_a_change(self):
        for key in (GOOD, GOOD + "2"):
            vercel_key.save_key(self.folder, key)
            self.assertEqual(vercel_key.read_key(self.folder), key)
            self.assertEqual([stat.S_IMODE(file.stat().st_mode) for file in self.folder.iterdir()], [0o600])

    def test_a_problem_at_vercel_does_not_call_the_key_wrong(self):
        for answer in (httpx.Response(503), httpx.ConnectError("offline")):
            with self.subTest(answer), patch.object(vercel_key.httpx, "get", side_effect=[answer]):
                with self.assertRaises(LocalAppError):
                    vercel_key.credit_left(GOOD)

    def test_an_unreadable_balance_still_accepts_the_key(self):
        for body, credit in (({"balance": "0"}, Decimal(0)), ({"balance": None}, None), ({}, None), ([], None)):
            with self.subTest(body), patch.object(vercel_key.httpx, "get", return_value=httpx.Response(200, json=body)):
                self.assertEqual(vercel_key.credit_left(GOOD), credit)
