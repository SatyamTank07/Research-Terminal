"""The admin page's routes (real PostgreSQL): adding people, resetting a password, switching a person off and on."""

import unittest

from fastapi.testclient import TestClient

from app.main import app
from app.models import ADMIN_ROLE
from app.routers import admin, usage
from app.routers.auth import SESSION_COOKIE
from app.services import auth_service
from tests.auth.fixtures import PASSWORD, TEST_DOMAIN, AuthTestCase


class AdminApiTests(AuthTestCase):
    def setUp(self):
        super().setUp()
        self.admin = self.add("admin", PASSWORD)
        self.admin.role = ADMIN_ROLE
        self.db.commit()
        self.client = self._client(self.admin)

    def _client(self, user):
        client = TestClient(app)
        client.cookies.set(SESSION_COOKIE, auth_service.start_session(self.db, user))
        return client

    def _listed(self, email):
        return next((u for u in self.client.get("/admin/users").json() if u["email"] == email), None)

    def test_nobody_but_the_admin_gets_in(self):
        other = self._client(self.add("other", PASSWORD))
        routes = [(method, route.path) for router in (admin.router, usage.router)
                  for route in router.routes for method in route.methods]
        self.assertEqual(len(routes), 10)
        for method, path in routes:
            with self.subTest(f"{method} {path}"):
                response = other.request(method, path.replace("{user_id}", str(self.admin.id)))
                self.assertEqual(response.status_code, 403)
                self.assertEqual(TestClient(app).request(method, path.replace("{user_id}", "1")).status_code, 401)

    def test_an_added_person_is_listed_and_then_sets_a_password(self):
        email = "new" + TEST_DOMAIN
        response = self.client.post("/admin/users", json={"email": " New" + TEST_DOMAIN, "full_name": " New Person "})
        self.assertEqual(response.status_code, 201)
        self.assertEqual((response.json()["email"], response.json()["full_name"]), (email, "New Person"))
        self.assertFalse(self._listed(email)["has_password"])
        TestClient(app).post("/auth/first-password", json={"email": email, "password": PASSWORD})
        listed = self._listed(email)
        self.assertTrue(listed["has_password"])
        self.assertNotIn("password_hash", listed)

    def test_a_wrong_or_repeated_email_is_refused_with_the_reason(self):
        for email, reason in (("not an email", "not an email address"), (self.admin.email, "already added")):
            with self.subTest(email):
                response = self.client.post("/admin/users", json={"email": email})
                self.assertEqual(response.status_code, 400)
                self.assertIn(reason, response.json()["detail"])

    def test_switching_off_logs_the_person_out_and_on_lets_them_back(self):
        user = self.add("person", PASSWORD)
        person = self._client(user)
        self.assertEqual(person.get("/user/me").status_code, 200)
        self.assertFalse(self.client.patch(f"/admin/users/{user.id}", json={"is_active": False}).json()["is_active"])
        self.assertEqual(person.get("/user/me").status_code, 401)
        self.assertTrue(self.client.patch(f"/admin/users/{user.id}", json={"is_active": True}).json()["is_active"])
        login = TestClient(app).post("/auth/login", json={"email": user.email, "password": PASSWORD})
        self.assertEqual(login.status_code, 200)

    def test_a_reset_removes_the_password(self):
        user = self.add("person", PASSWORD)
        self.assertFalse(self.client.post(f"/admin/users/{user.id}/reset-password").json()["has_password"])
        login = TestClient(app).post("/auth/login", json={"email": user.email, "password": PASSWORD})
        self.assertEqual(login.status_code, 401)

    def test_the_admin_cannot_lock_themselves_out(self):
        url = f"/admin/users/{self.admin.id}"
        self.assertEqual(self.client.patch(url, json={"is_active": False}).status_code, 400)
        self.assertEqual(self.client.post(f"{url}/reset-password").status_code, 400)
        self.assertEqual(self.client.get("/admin/users").status_code, 200)

    def test_an_unknown_user_is_not_found(self):
        self.assertEqual(self.client.post("/admin/users/0/reset-password").status_code, 404)


if __name__ == "__main__":
    unittest.main()
