"""Two real chat turns through the chat service, offline: a report is run and saved, then a question is answered from it."""

import asyncio
import json
import unittest

from app.models import ChatMessage, Conversation, ResearchRun
from app.schemas.chat import ChatRequest
from app.services.ai_usage import CHAT, AiAccount
from app.services.chat_service import stream_chat_service
from tests.golden.offline import offline
from tests.golden.scenarios import SCENARIOS
from tests.test_research_run_store import SavedRunCase


class TestQuestionAfterReport(SavedRunCase):
    def _turn(self, scenario_name: str):
        scenario = SCENARIOS[scenario_name]
        request = ChatRequest(message=scenario.query, conversation_id=self.conversation_id, stream=True)

        account = AiAccount(self.user.id, CHAT, "test-key")

        async def collect():
            return [json.loads(line[len("data: "):]) async for line in stream_chat_service(request, self.user, self.db, account)]

        with offline(scenario.structured_responses()):
            return asyncio.run(collect())[-1]

    def test_the_question_uses_the_run_the_first_turn_saved(self):
        self.assertEqual(self._turn("audit_aapl_2025")["type"], "result")
        reply = self._turn("question_from_saved_audit")
        self.assertIn("Revenue was $416.2B[[1]](#cite-1)", reply["response"])
        self.assertIsNone(reply["final_report"])
        self.db.expire_all()
        stored = self.db.get(ChatMessage, reply["message_id"])
        self.assertEqual((stored.content, stored.sources), (reply["response"], reply["sources"]))
        runs = self.db.query(ResearchRun).filter(ResearchRun.conversation_id == self.conversation_id).count()
        self.assertEqual(runs, 1)  # the question ran no second report
        self.assertEqual(self.db.get(Conversation, self.conversation_id).session_state["active_ticker"], "AAPL")


if __name__ == "__main__":
    unittest.main()
