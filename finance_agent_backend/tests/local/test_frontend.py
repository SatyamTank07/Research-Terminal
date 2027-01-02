"""One address serves the page and the API in the local app, and the app is unchanged everywhere else."""

import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.local.errors import LocalAppError
from app.local.frontend import serve_frontend
from app.main import app as deployed_app
from app.routers.auth import SESSION_COOKIE

BACKEND = Path(__file__).resolve().parents[2]
PAGE = "<title>the page</title>"
ASK_THE_APP = """
import json
from fastapi.testclient import TestClient
from app.main import app
from app.routers.auth import SESSION_COOKIE
client = TestClient(app, base_url="http://localhost:28417")
foreign = client.get("/health", headers={"Origin": "http://localhost:5173"}).headers
print(json.dumps({"page": client.get("/").text, "login": client.get("/user/me").status_code, "cookie": SESSION_COOKIE,
                  "other_sites": "access-control-allow-origin" in foreign}))
"""


def _built_frontend(case: unittest.TestCase) -> Path:
    folder = tempfile.TemporaryDirectory()
    case.addCleanup(folder.cleanup)
    root = Path(folder.name)
    (root / "index.html").write_text(PAGE)
    (root / "assets").mkdir()
    (root / "assets" / "app.js").write_text("run()")
    return root


class LocalFrontendTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.get("/")(lambda: {"message": "API"})
        app.get("/health")(lambda: {"status": "healthy"})
        serve_frontend(app, _built_frontend(self))
        self.client = TestClient(app, base_url="http://localhost:28417")

    def test_the_page_its_files_and_the_api_share_one_address(self):
        self.assertEqual(self.client.get("/").text, PAGE)
        self.assertEqual(self.client.get("/?c=12").text, PAGE)
        self.assertEqual(self.client.get("/assets/app.js").text, "run()")
        self.assertEqual(self.client.get("/health").json(), {"status": "healthy"})
        self.assertEqual(self.client.get("/missing").status_code, 404)

    def test_scripts_keep_their_type_when_another_program_has_changed_it(self):
        mimetypes.add_type("text/plain", ".js")  # as the registry of some Windows computers says
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "index.html").write_text(PAGE, encoding="utf-8")
            (Path(folder) / "app.js").write_text("1", encoding="utf-8")
            app = FastAPI()
            serve_frontend(app, Path(folder))
            reply = TestClient(app, base_url="http://localhost").get("/app.js")
        self.assertTrue(reply.headers["content-type"].startswith("text/javascript"))

    def test_files_outside_the_frontend_are_not_served(self):
        self.assertEqual(self.client.get("/%2e%2e/%2e%2e/etc/passwd").status_code, 404)

    def test_another_site_name_is_refused(self):
        self.assertEqual(self.client.get("/", headers={"Host": "evil.example"}).status_code, 400)
        self.assertEqual(self.client.get("/health", headers={"Host": "evil.example:28417"}).status_code, 400)

    def test_a_missing_build_is_said_in_words(self):
        with tempfile.TemporaryDirectory() as empty, self.assertRaisesRegex(LocalAppError, "build:local"):
            serve_frontend(FastAPI(), Path(empty))


class LocalModeTests(unittest.TestCase):
    def test_local_mode_serves_the_page_under_its_own_cookie(self):
        env = {**os.environ, "RESEARCH_TERMINAL_LOCAL": "true", "LOCAL_FRONTEND_DIR": str(_built_frontend(self)),
               "FRONTEND_ORIGINS": ""}
        reply = subprocess.run([sys.executable, "-c", ASK_THE_APP], cwd=BACKEND, env=env, capture_output=True, text=True,
                               timeout=60)
        self.assertEqual(reply.returncode, 0, reply.stderr[-2000:])
        self.assertEqual(json.loads(reply.stdout.splitlines()[-1]),
                         {"page": PAGE, "login": 401, "cookie": "research_terminal_local_session", "other_sites": False})

    def test_without_local_mode_the_app_is_the_api_alone(self):
        client = TestClient(deployed_app, base_url="https://app.example.com")
        self.assertIn("API is running", client.get("/").json()["message"])
        self.assertEqual(SESSION_COOKIE, "research_terminal_session")
        self.assertNotIn("frontend", [getattr(route, "name", None) for route in deployed_app.routes])
