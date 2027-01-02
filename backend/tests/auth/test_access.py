"""Who can reach what: every route needs a login unless it is listed here, and people see only their own chats."""

import importlib
import os
import pkgutil
import re
import unittest
from unittest.mock import patch

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app import routers
from app.config import settings
from app.main import app
from app.models import ChatMessage, Conversation
from app.routers.auth import SESSION_COOKIE
from app.routers.documents import upload_account
from app.services.ai_usage import UPLOAD, AiAccount
from app.services.gateway_keys import NO_CREDIT
from app.services import auth_service
from tests.auth.fixtures import PASSWORD, AuthTestCase

PUBLIC = {("GET", "/"), ("GET", "/health"), ("GET", "/db-status"),
          ("POST", "/auth/login"), ("POST", "/auth/first-password"), ("POST", "/auth/logout")}


def _routes():
    """(method, path) of every route of the app, also those left out of the API docs."""
    modules = [importlib.import_module(f"app.routers.{m.name}") for m in pkgutil.iter_modules(routers.__path__)]
    found = [r for module in modules if hasattr(module, "router") for r in module.router.routes]
    found += [r for r in app.routes if isinstance(r, APIRoute)]
    return {(method, route.path) for route in found for method in route.methods}


class EveryRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_every_documented_route_is_checked(self):
        documented = {(method.upper(), path) for path, item in app.openapi()["paths"].items() for method in item}
        self.assertEqual(documented - _routes(), set())

    def test_only_the_public_routes_work_without_a_login(self):
        closed = _routes() - PUBLIC
        self.assertGreater(len(closed), 10)
        for method, path in sorted(closed):
            for code in (None, "made-up-code"):
                with self.subTest(f"{method} {path}", code=code):
                    headers = {"Cookie": f"{SESSION_COOKIE}={code}"} if code else {}
                    response = self.client.request(method, re.sub(r"{\w+}", "x", path), headers=headers)
                    self.assertEqual(response.status_code, 401)

    def test_health_names_no_host_or_database(self):
        for path in ("/health", "/db-status"):
            body = self.client.get(path).text
            self.assertNotIn(settings.POSTGRES_DB, body)
            self.assertNotIn(settings.POSTGRES_HOST + ":", body)

    def test_a_browser_may_call_the_api_only_from_our_frontend(self):
        ours = settings.FRONTEND_ORIGINS[0]
        for origin, allowed in ((ours, ours), ("https://another-site.example", None)):
            with self.subTest(origin):
                response = self.client.get("/health", headers={"Origin": origin})
                self.assertEqual(response.headers.get("access-control-allow-origin"), allowed)


class TwoPeopleTests(AuthTestCase):
    def setUp(self):
        super().setUp()
        self.owner, self.other = self.add("owner", PASSWORD), self.add("other", PASSWORD)
        self.conversation = Conversation(user_id=self.owner.id, title="Owner's chat")
        self.db.add(self.conversation)
        self.db.flush()
        self.db.add(ChatMessage(conversation_id=self.conversation.id, user_id=self.owner.id, role="user", content="hi"))
        self.db.commit()
        self.url = f"/conversations/{self.conversation.id}"

    def _client(self, user):
        client = TestClient(app)
        client.cookies.set(SESSION_COOKIE, auth_service.start_session(self.db, user))
        return client

    def test_each_person_sees_only_their_own_chats(self):
        self.assertEqual([c["title"] for c in self._client(self.owner).get("/conversations").json()], ["Owner's chat"])
        self.assertEqual(self._client(self.other).get("/conversations").json(), [])
        self.assertEqual(self._client(self.other).get("/user/me").json()["email"], self.other.email)

    def test_nobody_opens_renames_clears_or_deletes_another_persons_chat(self):
        other = self._client(self.other)
        for response in (other.get(f"{self.url}/messages"), other.patch(self.url, json={"title": "Mine"}),
                         other.delete(f"{self.url}/messages"), other.delete(self.url)):
            self.assertEqual(response.status_code, 404)
        owner = self._client(self.owner)
        self.assertEqual(len(owner.get(f"{self.url}/messages").json()), 1)
        self.assertEqual(owner.patch(self.url, json={"title": "Renamed"}).json()["title"], "Renamed")
        self.assertEqual(owner.delete(self.url).status_code, 200)

    @patch("app.routers.chat.stream_chat_service")
    @patch("app.routers.chat.process_chat")
    def test_a_person_without_a_key_starts_no_ai_call(self, process_chat, stream_chat):
        for stream in (True, False):
            response = self._client(self.other).post("/chat", json={"message": "Analyze Tesla", "stream": stream})
            self.assertEqual((response.status_code, response.json()["detail"]), (403, NO_CREDIT))
        process_chat.assert_not_called()
        stream_chat.assert_not_called()

    def _pays_for_uploads(self, user):
        app.dependency_overrides[upload_account] = lambda: AiAccount(user.id, UPLOAD, "test-key")
        self.addCleanup(app.dependency_overrides.pop, upload_account)

    def test_ingest_reads_only_filing_files(self):
        self._pays_for_uploads(self.other)
        with patch("app.routers.documents.SECIngestionPipeline") as pipeline:
            response = self._client(self.other).post("/api/documents/ingest", json={"file_path": ".env"})
        self.assertEqual(response.status_code, 400)
        pipeline.assert_not_called()

    def test_an_upload_stays_in_its_own_folder_and_is_removed(self):
        self._pays_for_uploads(self.other)
        seen = []

        def read(path, progress_callback=None):
            with open(path, "rb") as f:
                seen.append((path, f.read()))
            return {"ticker": "AAPL"}

        with patch("app.routers.documents.SECIngestionPipeline") as pipeline:
            pipeline.return_value.run.side_effect = read
            for name in ("../../outside.htm", "..\\outside.htm", "outside.htm"):
                self._client(self.other).post("/api/documents/upload", files={"file": (name, b"<html>", "text/html")})
        self.assertEqual([content for _, content in seen], [b"<html>"] * 3)
        self.assertEqual({os.path.basename(path) for path, _ in seen}, {"outside.htm"})
        self.assertEqual(len({os.path.dirname(path) for path, _ in seen}), 3)
        for path, _ in seen:
            self.assertIn("filing-upload-", os.path.dirname(path))
            self.assertFalse(os.path.exists(os.path.dirname(path)))


if __name__ == "__main__":
    unittest.main()
