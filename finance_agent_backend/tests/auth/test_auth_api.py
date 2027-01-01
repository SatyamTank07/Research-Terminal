"""POST /auth/login, /auth/first-password and /auth/logout (real PostgreSQL)."""

import unittest

from fastapi.testclient import TestClient

from app.main import app
from app.routers.auth import SESSION_COOKIE
from app.services import auth_service
from tests.auth.fixtures import PASSWORD, TEST_DOMAIN, AuthTestCase


class AuthApiTests(AuthTestCase):
    def setUp(self):
        super().setUp()
        self.client = TestClient(app)

    def _post(self, path, email, password=PASSWORD):
        return self.client.post(f"/auth/{path}", json={"email": email, "password": password})

    def _session_user(self, code):
        return auth_service.session_user(self.db, code)

    def test_login_sets_a_cookie_that_scripts_and_other_sites_cannot_use(self):
        user = self.add("person", PASSWORD)
        response = self._post("login", user.email)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["email"], user.email)
        self.assertNotIn("password_hash", response.json())
        cookie = response.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=lax", cookie)
        self.assertEqual(self._session_user(response.cookies[SESSION_COOKIE]).id, user.id)

    def test_a_refused_login_sets_no_cookie(self):
        user = self.add("person", PASSWORD)
        for email, password in ((user.email, "a wrong password"), ("nobody" + TEST_DOMAIN, PASSWORD)):
            with self.subTest(email):
                response = self._post("login", email, password)
                self.assertEqual((response.status_code, response.json()["detail"]), (401, auth_service.LOGIN_REFUSED))
                self.assertNotIn("set-cookie", response.headers)

    def test_the_first_password_logs_in_and_works_once(self):
        user = self.add("person")
        response = self._post("first-password", user.email)
        self.assertEqual(response.status_code, 200)
        self.assertIsNotNone(self._session_user(response.cookies[SESSION_COOKIE]))
        self.assertEqual(self._post("first-password", user.email, "another long password").status_code, 400)

    def test_logout_ends_the_session_and_removes_the_cookie(self):
        code = self._post("login", self.add("person", PASSWORD).email).cookies[SESSION_COOKIE]
        self.assertEqual(self.client.post("/auth/logout").status_code, 204)
        self.assertIsNone(self._session_user(code))
        self.assertNotIn(SESSION_COOKIE, self.client.cookies)
        self.assertEqual(self.client.post("/auth/logout").status_code, 204)


if __name__ == "__main__":
    unittest.main()
