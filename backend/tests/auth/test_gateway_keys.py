"""Each person's AI calls run on their own key (real PostgreSQL, a fake gateway, nothing paid)."""

import json
import unittest
from decimal import Decimal
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.models import ADMIN_ROLE, AiCall, ChatMessage, CreditEntry, User
from app.routers.auth import SESSION_COOKIE
from app.services import auth_service, credit_service, gateway_keys
from app.services.ai_usage import CHAT, UPLOAD
from app.services.gateway_keys import NO_KEY, UNREADABLE, GatewayKeyError, open_account, set_key
from app.services.ingestion.embedder import SECBatchEmbedder
from tests.auth.fixtures import PASSWORD, TEST_DOMAIN, AuthTestCase
from tests.test_ai_usage import FakeGateway, answered_by

ENV_KEY = "vck_admin_key_of_the_env_file"
KEY = "vck_first_persons_own_key_AAAA"


class GatewayKeyCase(AuthTestCase):
    def setUp(self):
        super().setUp()
        for patcher in (patch.object(settings, "GATEWAY_KEYS_SECRET", Fernet.generate_key().decode()),
                        patch.dict("os.environ", {"VERCEL_AI_GATEWAY_API_KEY": ENV_KEY})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.admin = self.add("admin", PASSWORD)
        self.admin.role = ADMIN_ROLE
        self.db.commit()
        self.person = self.add("person", PASSWORD)
        credit_service.add_entry(self.db, self.person, Decimal(5))

    def _purge(self):
        self.db.rollback()
        mine = self.db.query(User.id).filter(User.email.like(f"%{TEST_DOMAIN}"))
        for paid in (AiCall, CreditEntry):
            self.db.query(paid).filter(paid.user_id.in_(mine)).delete(synchronize_session=False)
        self.db.commit()  # the next step begins with a rollback
        super()._purge()

    def client(self, user):
        client = TestClient(app)
        client.cookies.set(SESSION_COOKIE, auth_service.start_session(self.db, user))
        return client


class KeyStorageTests(GatewayKeyCase):
    def test_a_key_is_stored_encrypted_and_opens_an_account(self):
        set_key(self.db, self.person, f"  {KEY}\n")
        self.assertNotIn(KEY, self.person.gateway_key_encrypted)
        account = open_account(self.db, self.person, CHAT)
        self.assertEqual((account.user_id, account.api_key), (self.person.id, KEY))
        self.assertNotIn(KEY, repr(account))

    def test_without_a_readable_key_a_person_never_falls_back_to_the_admins(self):
        for prepare, reason in (
            (lambda: None, NO_KEY),
            (lambda: setattr(self.person, "gateway_key_encrypted", Fernet(Fernet.generate_key()).encrypt(b"x").decode()), UNREADABLE),
        ):
            prepare()
            with self.subTest(reason), self.assertRaises(GatewayKeyError) as refused:
                open_account(self.db, self.person, CHAT)
            self.assertEqual(str(refused.exception), reason)

    def test_the_admins_account_uses_the_key_of_the_env_file(self):
        self.assertEqual(open_account(self.db, self.admin, CHAT).api_key, ENV_KEY)

    def test_a_missing_secret_is_named_and_stores_nothing(self):
        with patch.object(settings, "GATEWAY_KEYS_SECRET", ""), self.assertRaises(GatewayKeyError) as refused:
            set_key(self.db, self.person, KEY)
        self.assertIn(gateway_keys.SECRET_ENV, str(refused.exception))
        self.assertIsNone(self.person.gateway_key_encrypted)


class AdminKeyRouteTests(GatewayKeyCase):
    def put(self, user, key):
        return self.client(self.admin).put(f"/admin/users/{user.id}/gateway-key", json={"key": key})

    def test_the_admin_sets_replaces_and_removes_a_key_and_sees_only_its_ending(self):
        for key in (KEY, KEY[:-4] + "BBBB"):
            response = self.put(self.person, key)
            self.assertEqual((response.status_code, response.json()["gateway_key_last4"]), (200, key[-4:]))
            self.assertNotIn(key[:-4], response.text)
        self.assertNotIn(KEY[:-4], self.client(self.admin).get("/admin/users").text)
        removed = self.client(self.admin).delete(f"/admin/users/{self.person.id}/gateway-key")
        self.assertIsNone(removed.json()["gateway_key_last4"])

    def test_a_key_that_would_charge_the_wrong_person_is_refused_without_repeating_it(self):
        set_key(self.db, self.add("other"), KEY)
        for user, key in ((self.person, KEY), (self.person, ENV_KEY), (self.person, "not-a-key"), (self.admin, KEY)):
            with self.subTest(key):
                response = self.put(user, key)
                self.assertEqual(response.status_code, 400)
                self.assertNotIn(key, response.text)


class ChatOnOwnKeyTests(GatewayKeyCase):
    def ask(self, gateway):
        set_key(self.db, self.person, KEY)
        with answered_by(gateway):
            response = self.client(self.person).post("/chat", json={"message": "What does a moat mean?"})
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def test_every_call_of_a_chat_runs_on_the_persons_key(self):
        gateway = FakeGateway()
        self.ask(gateway)
        self.assertGreater(len(gateway.sent), 0)
        self.assertEqual({key for key, _ in gateway.sent}, {f"Bearer {KEY}"})
        saved = self.db.query(AiCall).filter(AiCall.user_id == self.person.id)
        self.assertEqual({call.agent for call in saved}, {"supervisor"})
        self.assertEqual(saved.count(), len(gateway.sent))

    def test_the_admin_sees_what_each_person_has_spent(self):
        gateway = FakeGateway()
        self.ask(gateway)
        spent = {u["id"]: u["spent_usd"] for u in self.client(self.admin).get("/admin/users").json()}
        self.assertAlmostEqual(spent[self.person.id], 0.0012291 * len(gateway.sent))
        self.assertEqual(spent[self.admin.id], 0)

    def test_a_used_up_key_ends_the_chat_with_a_plain_sentence(self):
        for status, sentence in ((402, "Your credit is used up."), (401, "Your AI key no longer works.")):
            with self.subTest(status):
                last = self.ask(FakeGateway(status=status))[-1]
                self.assertEqual(last["type"], "error")
                self.assertTrue(last["message"].startswith(sentence), last["message"])
                kept = self.db.get(ChatMessage, last["message_id"])
                self.assertEqual((kept.content, kept.is_error), (last["message"], True))


class UploadOnOwnKeyTests(GatewayKeyCase):
    def upload(self, gateway):
        def ingest(path, progress_callback=None):
            SECBatchEmbedder().embed_texts(["Item 1. Business"])
            return {"ticker": "AAPL"}

        with answered_by(gateway), patch("app.routers.documents.SECIngestionPipeline") as pipeline:
            pipeline.return_value.run.side_effect = ingest
            return self.client(self.person).post("/api/documents/upload", files={"file": ("a.htm", b"<html>", "text/html")})

    def test_an_upload_runs_on_the_uploaders_key_and_is_saved_as_an_upload(self):
        set_key(self.db, self.person, KEY)
        gateway = FakeGateway()
        self.upload(gateway)
        self.assertEqual([key for key, _ in gateway.sent], [f"Bearer {KEY}"])
        call = self.db.query(AiCall).filter(AiCall.user_id == self.person.id).one()
        self.assertEqual((call.purpose, call.agent, call.ticker, call.route), (UPLOAD, "ingestion", "AAPL", None))

    def test_a_person_without_a_key_uploads_nothing(self):
        gateway = FakeGateway()
        response = self.upload(gateway)
        self.assertEqual((response.status_code, response.json()["detail"]), (403, NO_KEY))
        self.assertEqual(gateway.sent, [])

    def test_a_used_up_key_ends_the_upload_with_a_plain_sentence(self):
        set_key(self.db, self.person, KEY)
        self.assertIn("Your credit is used up.", self.upload(FakeGateway(status=402)).text)


if __name__ == "__main__":
    unittest.main()
