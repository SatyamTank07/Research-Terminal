"""The local app's own PostgreSQL: made at the first start, kept afterwards, in UTC like the Docker one."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text

from app.local.database import start_database
from app.local.errors import LocalAppError

pytest.importorskip("pixeltable_pgserver", reason="installed with requirements-local.txt only")


class LocalDatabaseTests(unittest.TestCase):
    def _run(self, url: str, *statements: str) -> list:
        """The first value of each statement that returns rows."""
        engine = create_engine(url)
        try:
            with engine.begin() as conn:
                results = [conn.execute(text(statement)) for statement in statements]
                return [result.scalar() for result in results if result.returns_rows]
        finally:
            engine.dispose()

    def test_it_is_made_once_and_keeps_its_data(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            folder = Path(home) / "database"
            url = start_database(folder)
            self._run(url, "CREATE EXTENSION vector", "CREATE TABLE kept (number INTEGER)", "INSERT INTO kept VALUES (7)")
            self.assertEqual(self._run(url, "SHOW timezone", "SELECT '[1,2]'::vector <=> '[1,2]'::vector"), ["UTC", 0])
            self.assertEqual(self._run(start_database(folder), "SELECT number FROM kept"), [7])

    def test_the_folder_may_have_letters_of_any_language(self):
        with tempfile.TemporaryDirectory(prefix="Ren\u00e9\u0926", ignore_cleanup_errors=True) as home:
            self.assertEqual(self._run(start_database(Path(home) / "database"), "SHOW server_encoding"), ["UTF8"])

    def test_the_reason_of_a_failed_start_is_kept(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home, \
                patch("pixeltable_pgserver.get_server", side_effect=OSError("disk is full")):
            with self.assertRaisesRegex(LocalAppError, "database-problems.log"):
                start_database(Path(home) / "database")
            self.assertIn("disk is full", (Path(home) / "database-problems.log").read_text(encoding="utf-8"))

    @unittest.skipIf(os.name == "nt", "Windows takes such folders, and many user names there have a space")
    def test_a_folder_with_a_space_is_refused_in_words(self):
        with tempfile.TemporaryDirectory(prefix="two words") as home, self.assertRaisesRegex(LocalAppError, "space"):
            start_database(Path(home) / "database")
