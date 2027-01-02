"""Every run and every agent step is recorded while it happens, however it ends (real PostgreSQL, a fake gateway)."""

import asyncio
import json
import logging
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import BaseModel

from app.agents.pipeline.contract import AgentSkipped, AgentSpec
from app.agents.pipeline.node import _resolved, make_agent_node
from app.agents.pipeline.orchestrator import MultiAgentOrchestrator
from app.agents.shared.llm_call import complete_once
from app.models import ActivityRun, ActivityStep, ActivityStepData, AiCall, AiCallText, AppLog, ChatMessage, Conversation
from app.schemas.chat import ChatRequest
from app.services import ai_texts, run_activity
from app.services.ai_usage import CHAT, UPLOAD, AiAccount, charged_to
from app.services.app_log import SavedLog
from app.services.chat_service import stream_chat_service
from app.services.gateway_keys import set_key
from app.services.run_activity import recorded_run
from tests.auth.test_gateway_keys import KEY, GatewayKeyCase
from tests.pipeline.fixtures import make_run_context
from tests.test_ai_usage import FakeGateway, answered_by

log = logging.getLogger("finance_agent.tests.run_activity")


def node(name, run, **fields):
    return make_agent_node(AgentSpec(name=name, label=name, output_key=name, run=run, milestone=lambda _: (None, None), **fields))


class ActivityCase(GatewayKeyCase):
    def account(self, user=None, purpose=CHAT):
        return AiAccount((user or self.person).id, purpose, KEY)

    def run_of(self, user=None):
        self.db.expire_all()
        return self.db.query(ActivityRun).filter(ActivityRun.user_id == (user or self.person).id).one()

    def steps(self, run):
        return {s.agent: s for s in self.db.query(ActivityStep).filter(ActivityStep.turn_id == run.turn_id)}

    def work(self, *nodes, user=None):
        """Runs the agents side by side, as one recorded run."""
        account = self.account(user)

        async def run():
            with charged_to(account), recorded_run(account):
                state = {"run": SimpleNamespace(run_context=make_run_context()), "outputs": {}}
                await asyncio.gather(*(one(state) for one in nodes))
        return run()


class StepTests(ActivityCase):
    def test_each_agent_is_recorded_as_it_ended(self):
        def fine(ctx, upstream):
            log.warning("fell back to the template")
            return "ok"

        def skips(ctx, upstream):
            raise AgentSkipped("no operating income")

        def fails(ctx, upstream):
            raise ValueError("bad key vck_abcdef123456")

        saved_log = SavedLog()
        saved_log.start()
        asyncio.run(self.work(
            node("moat", fine), node("forecast", skips), node("audit", fails),
            node("valuation", fine, needs=frozenset({"forecast"}), skip_message="no forecast"),
        ))
        saved_log.stop()
        run = self.run_of()
        self.addCleanup(self.db.query(AppLog).filter(AppLog.turn_id == run.turn_id).delete)
        self.assertEqual((run.status, run.message, run.warnings), ("finished", None, 1))  # the failure, logged by the node
        steps = self.steps(run)
        self.assertEqual({name: (s.status, s.message, s.warnings) for name, s in steps.items()}, {
            "moat": ("finished", None, 1),
            "forecast": ("skipped", "no operating income", 0),
            "audit": ("failed", "ValueError: bad key ***", 0),
            "valuation": ("skipped", "no forecast", 0),
        })
        self.assertTrue(all(s.finished_at >= s.started_at >= run.started_at for s in steps.values()))
        logged = self.db.query(AppLog.agent).filter(AppLog.turn_id == run.turn_id, AppLog.level == "ERROR").one()
        self.assertEqual(logged.agent, "audit")

    def test_a_step_is_visible_while_its_agent_works(self):
        seen = []

        def look(ctx, upstream):
            run = self.run_of()
            seen.append((run.status, run.finished_at, self.steps(run)["moat"].status))

        asyncio.run(self.work(node("moat", look)))
        self.assertEqual(seen, [("running", None, "running")])

    def test_runs_at_the_same_time_keep_their_own_steps(self):
        async def both():
            await asyncio.gather(self.work(node("moat", lambda c, u: 1), node("audit", lambda c, u: 1)),
                                 self.work(node("risk", lambda c, u: 1), user=self.admin))

        asyncio.run(both())
        self.assertEqual(set(self.steps(self.run_of())), {"moat", "audit"})
        self.assertEqual(set(self.steps(self.run_of(self.admin))), {"risk"})

    def test_work_goes_on_when_nothing_can_be_recorded(self):
        done = []
        with patch.object(run_activity, "SessionLocal", side_effect=RuntimeError("database down")):
            asyncio.run(self.work(node("moat", lambda c, u: done.append(1))))
        self.assertEqual(done, [1])

    def test_what_a_restart_cut_off_is_no_longer_running(self):
        asyncio.run(self.work(node("moat", lambda c, u: 1)))
        run = self.run_of()
        run.status = self.steps(run)["moat"].status = "running"
        self.db.commit()
        run_activity.mark_interrupted()
        run = self.run_of()
        self.assertEqual((run.status, self.steps(run)["moat"].status), ("interrupted", "interrupted"))


class Finding(BaseModel):
    moat: str


class StepDataTests(ActivityCase):
    """What an agent received and passed on is kept with the person's message."""

    def setUp(self):
        super().setUp()
        self.chat = Conversation(user_id=self.person.id, title="t")
        self.db.add(self.chat)
        self.db.flush()
        question = ChatMessage(conversation_id=self.chat.id, user_id=self.person.id, role="user", content="hi")
        self.db.add(question)
        self.db.commit()
        self.question_id = question.id

    def account(self, user=None, purpose=CHAT):
        account = super().account(user, purpose)
        account.message_id = self.question_id
        return account

    def data(self):
        self.db.expire_all()
        return {step.agent: (data.received, data.result) for step, data in self.db.query(ActivityStep, ActivityStepData)
                .join(ActivityStepData, ActivityStepData.step_id == ActivityStep.id)
                .filter(ActivityStep.turn_id == self.run_of().turn_id)}

    def test_every_agent_that_started_has_what_it_received_and_a_finished_one_its_result(self):
        def fails(ctx, upstream):
            raise ValueError("bad reply")

        nodes = [node("moat", lambda c, u: Finding(moat="brand"), uses=frozenset({"risk_audit", "forecast"})),
                 node("audit", fails), node("report", lambda c, u: Finding(moat="x"), writes_final=True),
                 node("valuation", fails, needs=frozenset({"forecast"}), skip_message="no forecast")]

        async def run():
            with charged_to(account := self.account()), recorded_run(account):
                state = {"run": SimpleNamespace(run_context=make_run_context()),
                         "outputs": {"risk_audit": Finding(moat="-"), "forecast": None, "financial_audit": Finding(moat="-")}}
                await asyncio.gather(*(one(state) for one in nodes))

        with self.assertLogs("finance_agent.agents.pipeline", "ERROR"):
            asyncio.run(run())
        data, context = self.data(), make_run_context()
        about = f"{context.ticker}, FY{context.fiscal_year}"
        self.assertEqual(data, {
            "moat": ({"about": about, "outputs": ["risk_audit"]}, {"moat": "brand"}),
            "audit": ({"about": about, "outputs": []}, None),
            "report": ({"about": about, "outputs": []}, None),
        })
        self.db.delete(self.chat)
        self.db.commit()
        self.assertEqual(self.data(), {})
        self.assertEqual(len(self.steps(self.run_of())), 4)

    def test_a_chat_deleted_meanwhile_does_not_disturb_the_agent(self):
        def work(ctx, upstream):
            self.db.delete(self.chat)
            self.db.commit()
            return Finding(moat="brand")

        with self.assertNoLogs("finance_agent", "WARNING"):
            asyncio.run(self.work(node("moat", work)))
        self.assertEqual(self.steps(self.run_of())["moat"].status, "finished")

    def test_the_supervisor_passes_on_the_company_the_year_and_the_inputs(self):
        context = make_run_context()
        turn = SimpleNamespace(run_context=context, saved_report=None, route="full_10k_report", parameter_notes=("WACC kept",))
        told = _resolved(turn)
        self.assertEqual((told["ticker"], told["fiscal_year"], told["report_type"], told["notes"]),
                         (context.ticker, context.fiscal_year, "full_10k_report", ["WACC kept"]))
        json.dumps(told)
        self.assertIsNone(_resolved(SimpleNamespace(run_context=None, saved_report=None)))


class ChatTests(ActivityCase):
    def ask(self, gateway):
        set_key(self.db, self.person, KEY)
        with answered_by(gateway):
            response = self.client(self.person).post("/chat", json={"message": "What does a moat mean?"})
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

    def test_a_chat_points_to_its_question(self):
        self.ask(FakeGateway())
        run = self.run_of()
        self.assertEqual((run.status, run.purpose, run.route), ("finished", CHAT, "conversational"))
        self.assertEqual(self.db.get(ChatMessage, run.message_id).content, "What does a moat mean?")
        self.assertEqual(self.steps(run)["supervisor"].status, "finished")

    def test_a_refused_key_fails_the_run_with_the_sentence_the_person_reads(self):
        self.ask(FakeGateway(status=402))
        run = self.run_of()
        self.assertEqual(run.status, "failed")
        self.assertTrue(run.message.startswith("Your credit is used up."), run.message)
        self.assertEqual(self.steps(run)["supervisor"].status, "failed")

    def texts(self):
        self.db.expire_all()
        return self.db.query(AiCallText).join(AiCall, AiCall.id == AiCallText.call_id).filter(AiCall.turn_id == self.run_of().turn_id)

    def test_the_prompt_and_reply_of_a_call_are_kept_with_the_message(self):
        self.ask(FakeGateway())
        first = self.texts().order_by(AiCallText.created_at).first()
        self.assertIn("What does a moat mean?", first.prompt)
        self.assertEqual((first.reply, first.message_id), ("ok", self.run_of().message_id))

    def test_a_failed_call_keeps_its_prompt(self):
        self.ask(FakeGateway(status=402))
        first = self.texts().first()
        self.assertIn("What does a moat mean?", first.prompt)
        self.assertIsNone(first.reply)

    def test_the_texts_go_with_the_chat_but_the_calls_and_their_cost_stay(self):
        for path in ("/conversations/{}", "/conversations/{}/messages"):
            with self.subTest(path):
                self.ask(FakeGateway())
                chat = self.db.query(Conversation).filter(Conversation.user_id == self.person.id).one()
                run_id, calls = self.run_of().turn_id, self.db.query(AiCall).filter(AiCall.user_id == self.person.id).count()
                self.assertGreater(self.texts().count(), 0)
                response = self.client(self.person).delete(path.format(chat.id))
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(self.texts().count(), 0)
                self.assertEqual(self.db.query(AiCall).filter(AiCall.user_id == self.person.id).count(), calls)
                self.db.query(ActivityRun).filter(ActivityRun.turn_id == run_id).delete()
                self.db.query(Conversation).filter(Conversation.user_id == self.person.id).delete()
                self.db.commit()

    def test_texts_older_than_30_days_are_deleted(self):
        self.ask(FakeGateway())
        kept = self.texts().count()
        old = self.texts().first()
        old.created_at -= timedelta(days=ai_texts.KEPT_DAYS, minutes=1)
        self.db.commit()
        ai_texts.delete_old_texts()
        self.assertEqual(self.texts().count(), kept - 1)

    def test_a_chat_deleted_while_it_is_answered_keeps_the_cost_without_an_error(self):
        account = self.account()
        account.message_id = "deleted"
        with charged_to(account), answered_by(FakeGateway()), self.assertNoLogs("finance_agent", "WARNING"):
            complete_once("openai/gpt-4o-mini", "hi")
        self.assertEqual(self.db.query(AiCall).filter(AiCall.turn_id == account.turn_id).count(), 1)

    def leave_after(self, last_event_type):
        """The person closes the page right after an event of this type."""
        async def events(*_, **__):
            yield {"type": "status", "node": "supervisor", "message": "Working"}
            yield {"type": "result", "response": "An answer", "updated_session_state": None}

        async def read():
            stream = stream_chat_service(ChatRequest(message="hi"), self.person, self.db, self.account())
            async for line in stream:
                if json.loads(line[6:])["type"] == last_event_type:
                    await stream.aclose()

        with patch.object(MultiAgentOrchestrator, "astream_run", events):
            asyncio.run(read())
        self.addCleanup(self.db.query(Conversation).filter(Conversation.user_id == self.person.id).delete)
        return self.run_of().status

    def test_closing_the_page_before_the_answer_stops_the_run(self):
        self.assertEqual(self.leave_after("status"), "stopped")

    def test_closing_the_page_with_the_answer_on_screen_does_not(self):
        self.assertEqual(self.leave_after("result"), "finished")


class UploadTests(ActivityCase):
    def upload(self, **pipeline_run):
        set_key(self.db, self.person, KEY)
        with patch("app.routers.documents.SECIngestionPipeline") as pipeline:
            pipeline.return_value.run.configure_mock(**pipeline_run)
            self.client(self.person).post("/api/documents/upload", files={"file": ("ko-2025.htm", b"<html>", "text/html")})
        return self.run_of()

    def test_an_upload_is_a_run_with_its_file_and_company(self):
        run = self.upload(return_value={"ticker": "KO"})
        self.assertEqual((run.status, run.purpose, run.file_name, run.ticker), ("finished", UPLOAD, "ko-2025.htm", "KO"))
        self.assertEqual(self.steps(run)["ingestion"].status, "finished")

    def test_a_failed_upload_says_why(self):
        run = self.upload(side_effect=ValueError("not a 10-K"))
        self.assertEqual((run.status, run.file_name, run.message), ("failed", "ko-2025.htm", "ValueError: not a 10-K"))
