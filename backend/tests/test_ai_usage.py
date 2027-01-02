"""Every AI call made for a person is saved with its cost (real PostgreSQL, a fake gateway, nothing paid)."""

import asyncio
import json
import re
import unittest
import uuid
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
from unittest.mock import patch

import httpx2  # the client library the OpenAI SDK sends with
import openai

from app.agents.pipeline.contract import AgentSpec
from app.agents.pipeline.node import make_agent_node
from app.agents.pipeline.run_state import ResearchRunState
from app.agents.shared.llm_call import complete_once
from app.database import SessionLocal
from app.models import AiCall, User
from app.services import ai_gateway, ai_usage
from app.services.ai_usage import CHAT, AiAccount, charged_to, current_account, label_turn, read_call
from tests.pipeline.fixtures import make_run_context

# The parts of real gateway replies that carry the cost; each kind of call states it in its own place.
CHAT_REPLY = {
    "id": "gen-1", "object": "chat.completion", "created": 1, "model": "openai/gpt-4o-mini",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 8070, "completion_tokens": 31, "total_tokens": 8101, "cost": 0.0012291},
}
DECISION_REPLY = {
    "model": "typesafe-ai/jev-1.14.0", "answers": [],
    "usage": {"input_tokens": 15514, "output_tokens": 3292, "total_tokens": 18806},
    "provider_metadata": {"gateway": {"cost": "0.000651588"}},
}
EMBEDDING_REPLY = {
    "object": "list", "model": "openai/text-embedding-3-small",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "usage": {"prompt_tokens": 8, "total_tokens": 8}, "providerMetadata": {"gateway": {"cost": "0.00000016"}},
}
REPLIES = {"chat/completions": CHAT_REPLY, "decisions": DECISION_REPLY, "embeddings": EMBEDDING_REPLY}


class FakeGateway:
    """Answers the app's own recording HTTP client; only the network behind it is replaced."""

    def __init__(self, status: int = 200):
        self.status = status
        self.sent: list = []  # (Authorization header, last chat message or None) of every request
        self.client = ai_gateway.RecordingClient(transport=httpx2.MockTransport(self._answer))

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        messages = json.loads(request.read()).get("messages") or [{}]
        self.sent.append((request.headers["authorization"], messages[-1].get("content")))
        if self.status != 200:
            return httpx2.Response(self.status, json={"error": {"message": "refused"}})
        return httpx2.Response(200, json=next(r for kind, r in REPLIES.items() if request.url.path.endswith(kind)))


@contextmanager
def answered_by(gateway: FakeGateway) -> Iterator[FakeGateway]:
    """Sends every AI call made inside the block to the fake gateway."""
    with patch.object(ai_gateway, "http_client", lambda: gateway.client), \
            patch.object(ai_gateway, "load_dotenv", lambda **_: None):  # it would bring the real key back
        yield gateway


class AiUsageCase(unittest.TestCase):
    def setUp(self):
        self.db = SessionLocal()
        self.addCleanup(self.db.close)
        self.users = [self._user() for _ in range(2)]
        for context in (patch.dict("os.environ", {"VERCEL_AI_GATEWAY_API_KEY": "vck_admin"}), answered_by(FakeGateway())):
            self.gateway = context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def _user(self) -> int:
        user = User(username=f"test-{uuid.uuid4().hex[:12]}")
        self.db.add(user)
        self.db.commit()
        self.addCleanup(self._remove, user.id)
        return user.id

    def _remove(self, user_id):
        self.db.rollback()
        self.db.query(AiCall).filter(AiCall.user_id == user_id).delete()
        self.db.query(User).filter(User.id == user_id).delete()
        self.db.commit()

    def calls(self, user_id):
        self.db.expire_all()
        return self.db.query(AiCall).filter(AiCall.user_id == user_id).order_by(AiCall.created_at).all()


class RecordingTests(AiUsageCase):
    def test_every_kind_of_call_is_saved_with_the_cost_the_gateway_stated(self):
        with charged_to(AiAccount(self.users[0], CHAT, "vck_first", conversation_id="conv-1")):
            ai_gateway.chat_model("openai/gpt-4o-mini").invoke("hi")
            ai_gateway.embeddings().embed_query("revenue")
            ai_gateway.evaluate_choices("typesafe-ai/jev-1.14.0", "text", [])
        saved = {c.model: (c.input_tokens, c.output_tokens, c.cost_usd) for c in self.calls(self.users[0])}
        self.assertEqual(saved, {
            "openai/gpt-4o-mini": (8070, 31, Decimal("0.0012291")),
            "openai/text-embedding-3-small": (8, None, Decimal("0.00000016")),
            "typesafe-ai/jev-1.14.0": (15514, 3292, Decimal("0.000651588")),
        })

        self.assertTrue(all(c.error is None and c.duration_ms >= 0 for c in self.calls(self.users[0])))

    def test_a_call_made_for_nobody_saves_nothing(self):
        before = self.db.query(AiCall).filter(AiCall.user_id.is_(None)).count()
        ai_gateway.chat_model("openai/gpt-4o-mini").invoke("a script")
        self.assertEqual(self.db.query(AiCall).filter(AiCall.user_id.is_(None)).count(), before)

    def test_a_refused_call_is_saved_with_the_reason_and_no_cost(self):
        with answered_by(FakeGateway(status=402)), charged_to(AiAccount(self.users[0], CHAT, "vck_first")), \
                self.assertRaises(openai.APIStatusError):
            ai_gateway.chat_model("openai/gpt-4o-mini").invoke("hi")
        call = self.calls(self.users[0])[0]
        self.assertEqual((call.model, call.error, call.cost_usd), ("openai/gpt-4o-mini", "HTTP 402: refused", None))

    def test_every_attempt_that_timed_out_is_saved(self):
        def too_slow(request):
            raise httpx2.ReadTimeout("no answer", request=request)

        gateway = FakeGateway()
        gateway.client = ai_gateway.RecordingClient(transport=httpx2.MockTransport(too_slow))
        with answered_by(gateway), charged_to(AiAccount(self.users[0], CHAT, "vck_first")), \
                self.assertRaises(openai.APITimeoutError):
            ai_gateway.chat_model("openai/gpt-4o-mini", max_retries=1).invoke("hi")
        self.assertEqual([c.error for c in self.calls(self.users[0])], ["ReadTimeout: no answer"] * 2)

    def test_the_running_app_refuses_a_call_that_nobody_is_charged_for(self):
        ai_usage.require_accounts()
        self.addCleanup(ai_usage.require_accounts, False)
        with self.assertRaises(RuntimeError):
            ai_gateway.chat_model("openai/gpt-4o-mini").invoke("hi")
        self.assertEqual(self.gateway.sent, [])

    def test_the_answer_arrives_when_the_save_fails(self):
        with charged_to(AiAccount(self.users[0], CHAT, "vck_first")), \
                patch.object(ai_usage, "SessionLocal", side_effect=RuntimeError("database down")), \
                self.assertLogs("finance_agent.services.ai_usage", "ERROR") as log:
            self.assertEqual(ai_gateway.chat_model("openai/gpt-4o-mini").invoke("hi").content, "ok")
        self.assertIn("0.0012291", log.output[0])

    def test_a_reply_without_a_cost_is_saved_as_unknown_not_as_free(self):
        self.assertIsNone(read_call({"model": "m", "usage": {"prompt_tokens": 3}})["cost_usd"])

    def test_a_turn_is_labelled_on_its_earlier_and_its_later_calls(self):
        with charged_to(AiAccount(self.users[0], CHAT, "vck_first")):
            complete_once("openai/gpt-4o-mini", "route this")
            label_turn("full_10k_report", "AAPL")
            complete_once("openai/gpt-4o-mini", "write this")
        labels = [(c.route, c.ticker) for c in self.calls(self.users[0])]
        self.assertEqual(labels, [("full_10k_report", "AAPL")] * 2)

    def test_the_cost_stays_when_the_person_is_deleted(self):
        with charged_to(AiAccount(self.users[0], CHAT, "vck_first")) as account:
            complete_once("openai/gpt-4o-mini", "hi")
        self.db.query(User).filter(User.id == self.users[0]).delete()
        self.db.commit()
        left = self.db.query(AiCall).filter(AiCall.turn_id == account.turn_id)
        self.assertEqual([(c.user_id, c.cost_usd) for c in left], [(None, Decimal("0.0012291"))])
        left.delete()
        self.db.commit()


class ParallelRunTests(AiUsageCase):
    def test_two_people_running_agents_at_once_each_use_and_pay_for_their_own_key(self):
        def agent(name):
            def run(run_ctx, upstream):
                for _ in range(3):
                    complete_once("openai/gpt-4o-mini", f"for {current_account().user_id}")
                return name
            return make_agent_node(AgentSpec(name=name, label=name, output_key=name, run=run, milestone=lambda _: (None, None)))

        nodes = [agent("strategist"), agent("auditor"), agent("risk")]

        async def turn(user_id):
            state: ResearchRunState = {"run": SimpleNamespace(run_context=make_run_context()), "outputs": {}}
            with charged_to(AiAccount(user_id, CHAT, f"vck_{user_id}", conversation_id=f"conv-{user_id}")):
                await asyncio.gather(*(node(state) for node in nodes))

        async def both():
            await asyncio.gather(*(turn(user_id) for user_id in self.users))

        asyncio.run(both())
        for user_id in self.users:
            calls = self.calls(user_id)
            self.assertEqual(sorted(c.agent for c in calls), sorted(["strategist", "auditor", "risk"] * 3))
            self.assertEqual({c.conversation_id for c in calls}, {f"conv-{user_id}"})
            self.assertEqual(len({c.turn_id for c in calls}), 1)
        expected = {(f"Bearer vck_{user_id}", f"for {user_id}") for user_id in self.users}
        self.assertEqual(set(self.gateway.sent), expected)


class OneDoorTests(unittest.TestCase):
    """A client built anywhere else would make calls that nobody is charged for."""

    APP = Path(ai_gateway.__file__).parents[1]

    def test_only_the_gateway_module_builds_ai_clients(self):
        built = re.compile(r"\b(ChatOpenAI|OpenAIEmbeddings|OpenAI|AsyncOpenAI|init_chat_model)\(")
        found = {path.name for path in self.APP.rglob("*.py") if built.search(path.read_text(encoding="utf-8"))}
        self.assertEqual(found, {"ai_gateway.py"})

    def test_every_client_it_builds_uses_the_recording_http_client(self):
        source = Path(ai_gateway.__file__).read_text(encoding="utf-8")
        built = re.findall(r"(?:ChatOpenAI|OpenAIEmbeddings|OpenAI)\((?:[^()]|\([^()]*\))*\)", source)
        self.assertEqual(len(built), 3)
        for call in built:
            self.assertIn("http_client=http_client()", call)
        self.assertIsInstance(ai_gateway.http_client(), ai_gateway.RecordingClient)


if __name__ == "__main__":
    unittest.main()
