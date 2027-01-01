"""Throwaway users for the login tests (real PostgreSQL); every one is removed after its test."""

import unittest

from app.database import SessionLocal, init_db
from app.models import User
from app.services import auth_service

TEST_DOMAIN = "@login-tests.invalid"
PASSWORD = "a long enough password"


class AuthTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        self.db = SessionLocal()
        self.addCleanup(self.db.close)
        self.addCleanup(self._purge)
        self._purge()

    def _purge(self):
        self.db.rollback()
        self.db.query(User).filter(User.email.like(f"%{TEST_DOMAIN}")).delete(synchronize_session=False)
        self.db.commit()

    def add(self, name: str, password: str | None = None) -> User:
        user = auth_service.add_user(self.db, name + TEST_DOMAIN)
        if password:
            auth_service.set_first_password(self.db, user.email, password)
        return user
