"""Accounts, passwords and login sessions (app/services/auth_service.py)."""

import unittest
from datetime import timedelta

from sqlalchemy.orm import Session

from app.database import engine
from app.models import ADMIN_ROLE, USER_ROLE, LoginSession, User
from app.services import auth_service
from app.services.auth_service import AuthError
from tests.auth.fixtures import PASSWORD, TEST_DOMAIN, AuthTestCase


class PasswordTests(unittest.TestCase):
    def test_a_password_matches_only_its_own_hash(self):
        stored = auth_service.hash_password(PASSWORD)
        self.assertNotIn(PASSWORD, stored)
        self.assertTrue(auth_service.password_matches(PASSWORD, stored))
        self.assertFalse(auth_service.password_matches(PASSWORD + "x", stored))
        self.assertNotEqual(stored, auth_service.hash_password(PASSWORD))  # salted


class AddedUserTests(AuthTestCase):
    def test_an_added_email_is_a_plain_user_without_a_password(self):
        user = self.add("New.Person")
        self.assertEqual((user.email, user.role, user.password_hash), ("new.person" + TEST_DOMAIN, USER_ROLE, None))
        self.assertNotIn("person", user.username)

    def test_an_email_is_added_once_and_must_look_like_one(self):
        self.add("person")
        with self.assertRaises(AuthError):
            self.add("PERSON")
        with self.assertRaises(AuthError):
            auth_service.add_user(self.db, "not an email")


class FirstPasswordTests(AuthTestCase):
    def test_it_works_once_and_then_logs_in(self):
        user = self.add("person")
        auth_service.set_first_password(self.db, user.email.upper(), PASSWORD)
        self.assertEqual(auth_service.log_in(self.db, user.email, PASSWORD).id, user.id)
        with self.assertRaisesRegex(AuthError, "can't set a password"):
            auth_service.set_first_password(self.db, user.email, "another long password")
        self.assertEqual(auth_service.log_in(self.db, user.email, PASSWORD).id, user.id)

    def test_it_is_refused_for_an_unknown_switched_off_or_admin_email(self):
        off, admin = self.add("off"), self.add("admin")
        auth_service.set_active(self.db, off.email, False)
        admin.role = ADMIN_ROLE
        self.db.commit()
        for email in ("nobody" + TEST_DOMAIN, off.email, admin.email):
            with self.subTest(email), self.assertRaises(AuthError) as refused:
                auth_service.set_first_password(self.db, email, PASSWORD)
            self.assertEqual(str(refused.exception), auth_service.FIRST_PASSWORD_REFUSED)

    def test_a_short_password_is_refused(self):
        user = self.add("person")
        with self.assertRaisesRegex(AuthError, "10 to 200"):
            auth_service.set_first_password(self.db, user.email, "short")
        self.assertIsNone(user.password_hash)


class LogInTests(AuthTestCase):
    def _refused(self, email, password=PASSWORD):
        with self.assertRaises(AuthError) as refused:
            auth_service.log_in(self.db, email, password)
        self.assertEqual(str(refused.exception), auth_service.LOGIN_REFUSED)

    def test_every_refusal_reads_the_same(self):
        no_password, off = self.add("new"), self.add("off", PASSWORD)
        auth_service.set_active(self.db, off.email, False)
        for email in ("nobody" + TEST_DOMAIN, no_password.email, off.email):
            with self.subTest(email):
                self._refused(email)

    def test_five_wrong_tries_lock_the_account_for_a_while(self):
        user = self.add("person", PASSWORD)
        for _ in range(auth_service.MAX_FAILED_LOGINS):
            self._refused(user.email, "a wrong password")
        self._refused(user.email)  # the right one, while locked
        user.locked_until = auth_service._now() - timedelta(seconds=1)
        self.db.commit()
        self.assertEqual(auth_service.log_in(self.db, user.email, PASSWORD).id, user.id)

    def test_a_right_password_clears_earlier_wrong_tries(self):
        user = self.add("person", PASSWORD)
        for _ in range(2):
            for _ in range(auth_service.MAX_FAILED_LOGINS - 1):
                self._refused(user.email, "a wrong password")
            auth_service.log_in(self.db, user.email, PASSWORD)


class SessionTests(AuthTestCase):
    def setUp(self):
        super().setUp()
        self.user = self.add("person", PASSWORD)
        self.token = auth_service.start_session(self.db, self.user)

    def _logged_in(self, token=None):
        return auth_service.session_user(self.db, token or self.token) is not None

    def test_a_session_code_finds_its_user_and_is_not_stored(self):
        self.assertEqual(auth_service.session_user(self.db, self.token).id, self.user.id)
        stored = self.db.query(LoginSession).filter(LoginSession.user_id == self.user.id).one()
        self.assertNotIn(self.token, stored.token_hash)
        self.assertIsNone(auth_service.session_user(self.db, None))
        self.assertFalse(self._logged_in(stored.token_hash))

    def test_logging_out_ends_only_that_login(self):
        other = auth_service.start_session(self.db, self.user)
        auth_service.end_session(self.db, self.token)
        self.assertFalse(self._logged_in())
        self.assertTrue(self._logged_in(other))

    def test_an_expired_login_is_refused_and_cleared_at_the_next_one(self):
        self.db.query(LoginSession).filter(LoginSession.user_id == self.user.id).update(
            {"expires_at": auth_service._now() - timedelta(seconds=1)})
        self.db.commit()
        self.assertFalse(self._logged_in())
        auth_service.start_session(self.db, self.user)
        self.assertEqual(self.db.query(LoginSession).filter(LoginSession.user_id == self.user.id).count(), 1)

    def test_switching_off_ends_the_login_even_after_switching_on_again(self):
        auth_service.set_active(self.db, self.user.email, False)
        self.assertFalse(self._logged_in())
        auth_service.set_active(self.db, self.user.email, True)
        self.assertFalse(self._logged_in())
        self.assertEqual(auth_service.log_in(self.db, self.user.email, PASSWORD).id, self.user.id)

    def test_a_reset_ends_the_login_and_allows_a_new_first_password(self):
        auth_service.reset_password(self.db, self.user.email)
        self.assertFalse(self._logged_in())
        with self.assertRaises(AuthError):
            auth_service.log_in(self.db, self.user.email, PASSWORD)
        auth_service.set_first_password(self.db, self.user.email, "another long password")
        auth_service.log_in(self.db, self.user.email, "another long password")


class AdminTests(AuthTestCase):
    def test_start_up_leaves_an_admin(self):
        self.assertGreaterEqual(self.db.query(User).filter(User.role == ADMIN_ROLE).count(), 1)

    def test_the_admin_cannot_be_reset_or_switched_off(self):
        admin = self.add("admin", PASSWORD)
        admin.role = ADMIN_ROLE
        self.db.commit()
        for change in (lambda: auth_service.reset_password(self.db, admin.email),
                       lambda: auth_service.set_active(self.db, admin.email, False)):
            with self.assertRaisesRegex(AuthError, "admin account"):
                change()

    def test_set_admin_gives_the_admin_its_login(self):
        # Inside a transaction that is rolled back: this is the database's real admin.
        with engine.connect() as connection, connection.begin() as transaction:
            db = Session(bind=connection, join_transaction_mode="create_savepoint")
            admin = auth_service.set_admin(db, "Owner" + TEST_DOMAIN, PASSWORD)
            logged_in = auth_service.log_in(db, "owner" + TEST_DOMAIN, PASSWORD)
            self.assertEqual((logged_in.id, logged_in.role), (admin.id, ADMIN_ROLE))
            db.close()
            transaction.rollback()
        self.assertIsNone(auth_service.find_user(self.db, "owner" + TEST_DOMAIN))

    def test_the_admin_cannot_take_another_users_email(self):
        user = self.add("person")
        with self.assertRaisesRegex(AuthError, "another user"):
            auth_service.set_admin(self.db, user.email, PASSWORD)


if __name__ == "__main__":
    unittest.main()
