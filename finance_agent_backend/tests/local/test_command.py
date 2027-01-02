"""Typing `research-terminal`: what it hands to the app, and what a second start does."""

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from app.local import command
from app.local.errors import LocalAppError
from app.local.running import RunningApp
from app.local.vercel_key import save_key

BACKEND = Path(__file__).resolve().parents[2]
ANOTHER_START = """
import sys
from pathlib import Path
from app.local.running import RunningApp
running = RunningApp(Path(sys.argv[1]))
print(running.claim(), flush=True)
running.announce(28555)
sys.stdin.readline()
"""


class CommandTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.folder = Path(home.name).resolve()
        environment = patch.dict(os.environ, {command.HOME_ENV: str(self.folder)})
        environment.start()
        self.addCleanup(environment.stop)
        browser = patch.object(command.webbrowser, "open")
        self.browser = browser.start()
        self.addCleanup(browser.stop)

    def _type(self, *words: str) -> tuple[int, str]:
        shown = StringIO()
        with redirect_stdout(shown), redirect_stderr(shown):
            return command.main(list(words)), shown.getvalue()

    def _other_start(self) -> subprocess.Popen:
        """Another program holding the folder: the lock is per program, so this test cannot hold it itself."""
        other = subprocess.Popen([sys.executable, "-c", ANOTHER_START, str(self.folder)], cwd=BACKEND, text=True,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.addCleanup(other.communicate)
        self.assertEqual(other.stdout.readline(), "True\n")
        return other

    def test_a_second_start_opens_the_running_app(self):
        self._other_start()
        with patch.object(command, "start_database") as database:
            self.assertEqual(self._type()[0], 0)
        self.browser.assert_called_once_with("http://localhost:28555")
        database.assert_not_called()

    def test_a_crashed_start_does_not_block_the_next(self):
        other = self._other_start()
        other.kill()
        other.wait()
        running = RunningApp(self.folder)
        self.assertTrue(running.claim())
        self.assertIsNone(running.port())
        running.release()

    def test_the_app_gets_the_saved_key_and_its_own_database(self):
        save_key(self.folder, "vck_saved")
        with patch.dict(os.environ), patch.object(command, "start_database", return_value="postgresql://own"), \
                patch.object(command, "_run_server") as server:
            self.assertEqual(self._type("--no-browser")[0], 0)
            self.assertEqual([os.environ[name] for name in ("RESEARCH_TERMINAL_LOCAL", "DATABASE_URL", "VERCEL_AI_GATEWAY_API_KEY")],
                             ["true", "postgresql://own", "vck_saved"])
        server.assert_called_once()
        self.assertTrue(RunningApp(self.folder).claim())

    def test_problems_are_said_in_words(self):
        for error, code, words in ((LocalAppError("Do this."), 1, "Do this."), (KeyboardInterrupt(), 0, "stopped"),
                                   (ValueError("odd"), 1, "could not run: ValueError: odd")):
            with self.subTest(words), patch.object(command, "start", side_effect=error), \
                    patch.object(command.logger, "exception"):
                result, shown = self._type()
                self.assertEqual(result, code)
                self.assertIn(words, shown)
                self.assertNotIn("Traceback", shown)
