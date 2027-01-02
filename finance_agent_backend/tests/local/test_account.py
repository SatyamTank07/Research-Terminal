"""The local app's one account: made once, on this computer only, and impossible to make on a server."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.database import Base, get_db
from app.local import account
from app.local.database import forget_password, start_database
from app.local.errors import LocalAppError
from app.main import app as deployed_app
from app.models import ADMIN_ROLE, User
from app.routers import auth, users

OWNER = {"email": "Owner@Example.com", "password": "a long enough password"}
HERE, ELSEWHERE = ("127.0.0.1", 50000), ("203.0.113.7", 50000)


class OnAServerTests(unittest.TestCase):
    def test_the_deployed_app_has_no_such_route(self):
        self.assertEqual([path for path in deployed_app.openapi()["paths"] if path.startswith("/local")], [])
        client = TestClient(deployed_app, client=HERE)
        self.assertEqual(client.get("/local/account").status_code, 404)
        self.assertEqual(client.post("/local/account", json=OWNER).status_code, 404)

    def test_another_computer_is_refused_even_in_local_mode(self):
        app = FastAPI()
        app.include_router(account.router)
        app.dependency_overrides[get_db] = lambda: self.fail("the database was asked")
        for client in (TestClient(app, client=ELSEWHERE), TestClient(app)):
            self.assertEqual(client.get("/local/account").status_code, 403)
            self.assertEqual(client.post("/local/account", json=OWNER).status_code, 403)


class LocalAccountTests(unittest.TestCase):
    """On a database of its own: the one in DATABASE_URL may hold a real admin."""

    @classmethod
    def setUpClass(cls):
        pytest.importorskip("pixeltable_pgserver", reason="installed with requirements-local.txt only")
        home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(home.cleanup)
        cls.url = start_database(Path(home.name) / "database")
        cls.engine = create_engine(cls.url)
        cls.addClassCleanup(cls.engine.dispose)

    def setUp(self):
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.drop_all(self.engine)
        Base.metadata.create_all(self.engine)
        self.session = sessionmaker(bind=self.engine)
        with self.session() as db:
            db.add(User(username="finance_user", email="user@financeagent.local", full_name="Finance User", role=ADMIN_ROLE))
            db.commit()
        app = FastAPI()
        for router in (account.router, auth.router, users.router):
            app.include_router(router)
        app.dependency_overrides[get_db] = self._db
        self.app = app
        self.client = self._browser()

    def _db(self):
        with self.session() as db:
            yield db

    def _browser(self) -> TestClient:
        return TestClient(self.app, client=HERE)

    def test_the_account_is_made_once_and_logged_in(self):
        self.assertEqual(self.client.get("/local/account").json(), {"exists": False})
        made = self.client.post("/local/account", json=OWNER)
        self.assertEqual((made.status_code, made.json()["email"], made.json()["full_name"]), (200, "owner@example.com", None))
        self.assertEqual(self.client.get("/user/me").json()["email"], "owner@example.com")
        self.assertEqual(self.client.get("/local/account").json(), {"exists": True})

        second = self._browser().post("/local/account", json={"email": "other@example.com", "password": "another long password"})
        self.assertEqual((second.status_code, second.json()["detail"]), (409, account.ACCOUNT_EXISTS))
        self.assertEqual(self._browser().post("/auth/login", json=OWNER).status_code, 200)

    def test_of_many_at_once_only_one_gets_the_account(self):
        tries = [{"email": f"person{n}@example.com", "password": "a long enough password"} for n in range(6)]
        with ThreadPoolExecutor(len(tries)) as pool:
            codes = list(pool.map(lambda body: self._browser().post("/local/account", json=body).status_code, tries))
        self.assertEqual(sorted(codes), [200] + [409] * 5)

    def test_a_bad_email_or_a_short_password_makes_no_account(self):
        for change, words in (({"email": "nobody"}, "not an email"), ({"password": "short"}, "10 to 200")):
            with self.subTest(words):
                refused = self.client.post("/local/account", json={**OWNER, **change})
                self.assertEqual(refused.status_code, 400)
                self.assertIn(words, refused.json()["detail"])
        self.assertEqual(self.client.get("/local/account").json(), {"exists": False})

    def test_a_form_on_another_website_cannot_make_it(self):
        """A browser sends such a form without asking first only as text, which is not read as JSON."""
        sent = self.client.post("/local/account", content='{"email": "a@b.co", "password": "a long enough password"}',
                                headers={"Content-Type": "text/plain"})
        self.assertEqual(sent.status_code, 422)
        self.assertEqual(self.client.get("/local/account").json(), {"exists": False})

    def test_a_forgotten_password_can_be_set_again(self):
        self.client.post("/local/account", json=OWNER)
        forget_password(self.url)
        self.assertEqual(self.client.get("/user/me").status_code, 401)
        self.assertEqual(self.client.get("/local/account").json(), {"exists": False})
        self.assertEqual(self.client.post("/local/account", json={**OWNER, "password": "a new long password"}).status_code, 200)

    def test_a_password_cannot_be_forgotten_before_the_first_start(self):
        Base.metadata.drop_all(self.engine)
        with self.assertRaisesRegex(LocalAppError, "no account yet"):
            forget_password(self.url)
