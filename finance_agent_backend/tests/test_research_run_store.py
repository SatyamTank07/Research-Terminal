"""Saved research runs: a run comes back from the database with the same facts and citations, and dies with its chat."""

import asyncio
import unittest
import uuid
from dataclasses import replace
from unittest.mock import patch

from sqlalchemy import null
from sqlalchemy.orm.attributes import flag_modified

from app.agents import MultiAgentOrchestrator
from app.agents.pipeline.run_state import FinishedRun
from app.agents.shared.citations import CitationRegistry
from app.agents.shared.facts import FactList, fill_slots
from app.agents.specialized.lead_synthesizer.report_citations import ReportCiter
from app.agents.specialized.lead_synthesizer.write import run_facts
from app.database import SessionLocal
from app.models import ChatMessage, Conversation, ResearchRun, User
from app.services import research_run_store as store
from tests.golden.offline import offline
from tests.golden.scenarios import SCENARIOS
from tests.pipeline.fixtures import make_run_context


def _finished_run(name: str) -> FinishedRun:
    """The run a golden scenario finishes with, from the real agents on the real filing."""
    scenario = SCENARIOS[name]
    with offline(scenario.structured_responses()):
        reply = MultiAgentOrchestrator().run(
            [{"role": "user", "content": scenario.query}], session_state=scenario.session_state
        )
    return reply.research_run


def _facts(outputs) -> FactList:
    return run_facts(outputs.get("financial_audit"), outputs.get("forecast"), outputs.get("dcf_valuation"),
                     outputs.get("business_moat"))


def _fact_sources(outputs, fiscal_year):
    """fact id -> the filing chunks or market input its citation points to, in order."""
    citer = ReportCiter(CitationRegistry(), fiscal_year, **outputs)
    return {fact.id: citer._fact_spec(fact.source) for fact in _facts(outputs)}


class SavedRunCase(unittest.TestCase):
    """Each test gets its own user, conversation and assistant message, removed afterwards."""

    def setUp(self):
        self.db = SessionLocal()
        self.user = User(username=f"test-{uuid.uuid4().hex[:12]}")
        self.db.add(self.user)
        self.db.commit()
        self.addCleanup(self._remove_user)
        self.conversation_id, self.message_id = self._chat()

    def _chat(self):
        conversation = Conversation(user_id=self.user.id, title="saved run test")
        self.db.add(conversation)
        self.db.commit()
        message = ChatMessage(conversation_id=conversation.id, user_id=self.user.id, role="assistant", content="Report")
        self.db.add(message)
        self.db.commit()
        return conversation.id, message.id

    def _remove_user(self):
        self.db.rollback()
        self.db.delete(self.db.get(User, self.user.id))
        self.db.commit()
        self.db.close()

    def _save(self, run: FinishedRun) -> str:
        run_id = store.save_run(run, self.user.id, self.conversation_id, self.message_id)
        self.assertIsNotNone(run_id)
        return run_id


class TestRoundTrip(SavedRunCase):
    def test_every_report_type_comes_back_with_the_same_outputs_facts_and_citations(self):
        for name in ("full_amzn_2025", "dcf_aapl_2025_overrides", "audit_aapl_2025", "moat_nvda_2026", "risk_tsla_2025"):
            with self.subTest(name):
                run = _finished_run(name)
                saved = store.load_run(self._save(run))
                produced = {key: value for key, value in run.outputs.items() if value is not None}
                self.assertEqual(saved.outputs, produced)
                self.assertEqual(list(_facts(saved.outputs)), list(_facts(produced)))
                year = run.context.fiscal_year
                self.assertEqual(_fact_sources(saved.outputs, year), _fact_sources(produced, year))
                self.assertEqual((saved.prose_slots, saved.notes), (run.prose_slots, run.notes))
                self.assertEqual(saved.grounding, run.grounding)
                self.assertIn("synthesizer", saved.grounding.prose)

    def test_the_saved_prose_is_in_slot_form(self):
        saved = store.load_run(self._save(_finished_run("dcf_aapl_2025_overrides")))
        template = saved.prose_slots["valuation_commentary"]
        self.assertIn("{wacc}", template)
        self.assertIn("9.0%", fill_slots(template, _facts(saved.outputs)))

    def test_the_run_keeps_what_it_was_about(self):
        run = _finished_run("dcf_aapl_2025_overrides")
        info = store.load_run(self._save(run)).info
        self.assertEqual((info.ticker, info.fiscal_year, info.route), ("AAPL", 2025, "dcf_valuation_only"))
        self.assertEqual(info.valuation_overrides, dict(run.context.valuation_overrides))
        self.assertEqual(info.output_keys, ("financial_audit", "forecast", "dcf_valuation"))
        self.assertEqual(info.conversation_id, self.conversation_id)


class TestSavingAndFinding(SavedRunCase):
    def _run(self, **context) -> FinishedRun:
        return FinishedRun(context=make_run_context(**context), outputs={"business_moat": None})

    def test_a_failed_save_is_logged_and_returns_none(self):
        with self.assertLogs("finance_agent.services.research_runs", "ERROR"):
            self.assertIsNone(store.save_run(self._run(), self.user.id, self.conversation_id, "no-such-message"))

    def test_a_run_saved_before_the_counts_were_kept_still_loads(self):
        run_id = self._save(self._run())
        self.db.get(ResearchRun, run_id).grounding = null()
        self.db.commit()
        self.assertIsNone(store.load_run(run_id).grounding)

    def test_a_run_that_no_longer_fits_the_schemas_counts_as_none(self):
        run_id = self._save(self._run())
        row = self.db.get(ResearchRun, run_id)
        row.outputs = {"financial_audit": {"a_field_from_an_old_version": 1}}
        flag_modified(row, "outputs")
        self.db.commit()
        with self.assertLogs("finance_agent.services.research_runs", "WARNING"):
            self.assertIsNone(store.load_run(run_id))

    def test_an_unknown_run_is_none(self):
        self.assertIsNone(store.load_run("no-such-run"))

    def test_runs_are_found_by_user_and_ticker_newest_first(self):
        older, newer = self._save(self._run()), self._save(self._run(fiscal_year=2024))
        self._save(self._run(ticker="MSFT", company_name="Microsoft"))
        self.assertEqual([info.id for info in store.find_runs(self.user.id, "aapl")], [newer, older])
        self.assertEqual(store.find_runs(self.user.id + 1_000_000, "AAPL"), [])

    def test_deleting_the_conversation_deletes_its_runs(self):
        run_id = self._save(self._run())
        self.db.delete(self.db.get(Conversation, self.conversation_id))
        self.db.commit()
        self.assertIsNone(store.load_run(run_id))

    def test_clearing_the_messages_deletes_their_runs(self):
        run_id = self._save(self._run())
        self.db.query(ChatMessage).filter(ChatMessage.conversation_id == self.conversation_id).delete()
        self.db.commit()
        self.assertIsNone(store.load_run(run_id))


class TestFinishedRun(unittest.TestCase):
    def test_a_chat_reply_leaves_no_run(self):
        self.assertIsNone(_finished_run("chat_what_is_dcf"))

    def test_the_stream_hands_over_the_same_run_as_the_sync_path(self):
        scenario = SCENARIOS["audit_aapl_2025"]

        async def last_event():
            events = [e async for e in MultiAgentOrchestrator().astream_run(user_query=scenario.query)]
            return events[-1]

        with offline(scenario.structured_responses()):
            streamed = asyncio.run(last_event())["research_run"]
        sync = _finished_run("audit_aapl_2025")
        self.assertEqual(streamed.outputs, sync.outputs)
        self.assertEqual(streamed.context, replace(sync.context, user_query=streamed.context.user_query))


if __name__ == "__main__":
    unittest.main()
