"""The kept replies, through the real SDK clients: nothing leaves the machine in a dry run, and a paid reply is replayed."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx2

from app.agents.shared.llm_call import complete_once
from app.services import ai_gateway
from app.models import ADMIN_ROLE
from app.services.ai_gateway import ChoiceQuestion, DecisionError, embeddings, evaluate_choices
from app.services.ai_usage import TEST, current_account
from evals.grounding.gateway import NOWHERE, REPORT, KeptPosts, shown_to_admin

REPLY = {"id": "1", "object": "chat.completion", "created": 1, "model": "m",
         "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "kept words"}}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
FAKE_GATEWAY = {"base_url": "http://gateway.invalid/v1", "api_key": "test"}


class TestKeptPosts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.sent = []
        patchers = [patch.object(ai_gateway, "_gateway_kwargs", lambda: dict(FAKE_GATEWAY)),
                    patch.object(httpx2.Client, "send", lambda client, request, **kwargs: self._send(request))]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.status = 200

    def _send(self, request):  # what would have left the machine
        self.sent.append(request)
        return httpx2.Response(self.status, json=REPLY, request=request)

    def test_a_dry_run_sends_no_chat_embedding_or_decision_call(self):
        posts = KeptPosts(cache_dir=self.folder)
        with posts.installed():
            with self.assertRaises(Exception):
                complete_once("openai/gpt-4o-mini", "hello")
            with self.assertRaises(Exception):
                embeddings().embed_query("hello")
            with self.assertRaises(DecisionError):
                evaluate_choices("jev", "text", [ChoiceQuestion("q", "?", (("a", "A"), ("b", "B")))])
        self.assertEqual((self.sent, posts.unpaid_calls, posts.complete()), ([], 3, False))
        self.assertIn("openai/gpt-4o-mini", posts.unpaid)

    def test_a_dry_run_has_no_real_address_or_key_even_if_nothing_is_caught(self):
        with KeptPosts(cache_dir=self.folder).installed():
            self.assertEqual(ai_gateway._gateway_kwargs(), NOWHERE)
            client = ai_gateway.chat_model("m").root_client
            self.assertEqual((str(client.base_url), client.api_key), ("http://127.0.0.1:9/v1/", "dry-run"))
        self.assertEqual(ai_gateway._gateway_kwargs(), FAKE_GATEWAY)

    def test_a_paid_reply_is_replayed_and_only_a_changed_prompt_is_paid_again(self):
        paid = KeptPosts(pay=True, cache_dir=self.folder)
        with paid.installed():
            self.assertEqual(complete_once("m", "hello"), "kept words")
        self.assertEqual((len(self.sent), paid.called, paid.complete()), (1, 1, True))
        dry = KeptPosts(cache_dir=self.folder)
        with dry.installed():
            self.assertEqual(complete_once("m", "hello"), "kept words")
            with self.assertRaises(Exception):
                complete_once("m", "hello again")
        self.assertEqual((len(self.sent), dry.kept, dry.unpaid_calls), (1, 1, 1))

    def test_a_failed_paid_call_is_not_kept_and_marks_the_run_incomplete(self):
        self.status = 400
        posts = KeptPosts(pay=True, cache_dir=self.folder)
        with posts.installed(), self.assertRaises(Exception):
            complete_once("m", "hello")
        self.assertEqual((posts.complete(), list(self.folder.iterdir()), json.dumps(dict(posts.errors))), (False, [], '{"400": 1}'))

    def test_a_failed_call_counts_against_its_own_report_only_unless_it_names_none(self):
        self.status = 400
        posts = KeptPosts(pay=True, cache_dir=self.folder)
        with posts.installed():
            for report, prompt in (("KO", "one"), ("", "two")):
                REPORT.set(report)
                with self.assertRaises(Exception):
                    complete_once("m", prompt)
                self.assertEqual((posts.complete("KO"), posts.complete("LOW")), (False, bool(report)))


class TestShownToAdmin(unittest.TestCase):
    def _open(self, admin):
        with patch("evals.grounding.gateway.SessionLocal") as session, patch.dict("os.environ", {ai_gateway.API_KEY_ENV: "test"}):
            query = session.return_value.__enter__.return_value.query.return_value
            query.filter.return_value.order_by.return_value.first.return_value = admin
            with shown_to_admin("KO", "financial_auditor"):
                return current_account()

    def test_paid_calls_are_charged_to_the_admin_as_a_test(self):
        account = self._open(SimpleNamespace(id=7, role=ADMIN_ROLE))
        self.assertEqual((account.user_id, account.purpose, account.ticker, account.is_admin), (7, TEST, "KO", True))
        self.assertIsNone(current_account())

    def test_without_an_admin_nothing_starts(self):
        with self.assertRaisesRegex(RuntimeError, "No admin"):
            self._open(None)


if __name__ == "__main__":
    unittest.main()
