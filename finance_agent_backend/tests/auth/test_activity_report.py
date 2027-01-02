"""The admin's Activity and Logs pages (real PostgreSQL, nothing paid)."""

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from app.models import ActivityRun, ActivityStep, ActivityStepData, AiCall, AiCallText, AppLog, ChatMessage, Conversation
from app.services.ai_usage import CHAT, UPLOAD
from tests.auth.test_gateway_keys import GatewayKeyCase

NOW = datetime.now(timezone.utc)


class ActivityReportCase(GatewayKeyCase):
    def setUp(self):
        super().setUp()
        self.page = self.client(self.admin)
        self.addCleanup(self._remove_logs)
        self.turns = []

    def _remove_logs(self):
        self.db.rollback()
        for table in (AppLog, AiCall):
            self.db.query(table).filter(table.turn_id.in_(self.turns)).delete()
        self.db.commit()

    def run_with(self, *steps, status="finished", minutes_ago=10, took=60, **fields):
        """Saves a run with (agent, status, warnings) steps, 10 seconds apart."""
        started = NOW - timedelta(minutes=minutes_ago)
        run = ActivityRun(**{"turn_id": str(uuid.uuid4()), "user_id": self.person.id, "purpose": CHAT, "status": status,
                             "started_at": started, "finished_at": took and started + timedelta(seconds=took), **fields})
        self.turns.append(run.turn_id)
        self.db.add(run)
        self.db.flush()
        for number, (agent, step_status, warnings) in enumerate(steps):
            at = started + timedelta(seconds=10 * number)
            self.db.add(ActivityStep(turn_id=run.turn_id, agent=agent, status=step_status, warnings=warnings, started_at=at,
                                     finished_at=None if step_status == "running" else at + timedelta(seconds=5)))
        self.db.commit()
        return run.turn_id

    def log(self, message, turn=None, **fields):
        turn = turn or str(uuid.uuid4())
        self.turns.append(turn)
        self.db.add(AppLog(**{"at": NOW, "level": "WARNING", "logger": "t", "message": message, "turn_id": turn,
                              "user_id": self.person.id, **fields}))
        self.db.commit()

    def listed(self, **params):
        return self.page.get("/admin/activity", params={"user_id": self.person.id, **params}).json()

    def logs(self, **params):
        return [row["message"] for row in
                self.page.get("/admin/logs", params={"user_id": self.person.id, **params}).json()["logs"]]


class RunListTests(ActivityReportCase):
    def test_each_list_shows_its_own_runs_newest_first(self):
        clean = self.run_with(("supervisor", "finished", 0), minutes_ago=7)
        warned = self.run_with(("supervisor", "finished", 2), minutes_ago=6)
        without_forecast = self.run_with(("forecasting_analyst", "skipped", 0), minutes_ago=5)
        failed = self.run_with(status="failed", minutes_ago=4)
        cut_off = self.run_with(status="interrupted", minutes_ago=3, took=None)
        stopped = self.run_with(status="stopped", minutes_ago=2)
        running = self.run_with(("supervisor", "finished", 0), ("risk_analyst", "running", 0), status="running",
                                minutes_ago=1, took=None)
        ids = lambda show: [run["id"] for run in self.listed(show=show)["runs"]]
        self.assertEqual(ids("all"), [running, stopped, cut_off, failed, without_forecast, warned, clean])
        self.assertEqual(ids("running"), [running])
        self.assertEqual(ids("problems"), [cut_off, failed, without_forecast, warned])

        first_two = self.listed(limit=2)
        self.assertEqual((first_two["total"], first_two["running"], len(first_two["runs"])), (7, 1, 2))
        row = first_two["runs"][0]
        self.assertEqual(row["working"], ["Risk Analyst"])
        self.assertAlmostEqual(row["seconds"], 60, delta=60)
        self.assertIsNone(self.listed()["runs"][2]["seconds"])  # nobody saw the end of a run that was cut off

    def test_a_row_names_the_work_its_cost_and_its_warnings(self):
        self.run_with(("supervisor", "finished", 1), ("risk_analyst", "failed", 2), route="full_10k_report", ticker="KO", warnings=3)
        for cost, error in (("0.01", None), ("0.02", None), (None, "HTTP 500")):
            self.db.add(AiCall(user_id=self.person.id, purpose=CHAT, turn_id=self.turns[0], model="m", error=error,
                               cost_usd=cost and Decimal(cost)))
        self.db.commit()
        row = self.listed()["runs"][0]
        self.assertEqual((row["type"], row["ticker"], row["person"]), ("Full 10-K report", "KO", self.person.email))
        self.assertEqual((row["seconds"], row["warnings"], row["missing_agents"], row["cost_usd"]), (60.0, 6, 1, 0.03))

    def test_an_upload_and_a_chat_without_a_type_have_a_name(self):
        self.run_with(purpose=UPLOAD, file_name="ko.htm", minutes_ago=2)
        self.run_with(minutes_ago=3)
        self.assertEqual([(r["type"], r["file_name"]) for r in self.listed()["runs"]], [("Upload", "ko.htm"), ("Chat", None)])


class RunDetailTests(ActivityReportCase):
    def ask(self, text):
        chat = Conversation(user_id=self.person.id, title="t")
        self.db.add(chat)
        self.db.flush()
        message = ChatMessage(conversation_id=chat.id, user_id=self.person.id, role="user", content=text)
        self.db.add(message)
        self.db.commit()
        return chat, message.id

    def test_a_run_tells_its_whole_story(self):
        _, message_id = self.ask("Full report on KO")
        run_id = self.run_with(("supervisor", "finished", 0), ("risk_analyst", "failed", 1), message_id=message_id)
        self.db.add(AiCall(user_id=self.person.id, purpose=CHAT, turn_id=run_id, agent="risk_analyst", model="m",
                           duration_ms=1540, error="HTTP 500"))
        self.log("fell back", run_id, agent="risk_analyst", trace="Traceback")
        self.log("of another run")
        run = self.page.get(f"/admin/activity/{run_id}").json()
        self.assertEqual(run["question"], "Full report on KO")
        self.assertEqual([(s["agent"], s["status"], s["after_seconds"], s["seconds"]) for s in run["steps"]],
                         [("Supervisor", "finished", 0.0, 5.0), ("Risk Analyst", "failed", 10.0, 5.0)])
        self.assertEqual([(c["agent"], c["seconds"], c["error"], c["cost_usd"]) for c in run["calls"]],
                         [("Risk Analyst", 1.5, "HTTP 500", None)])
        self.assertEqual([(line["message"], line["trace"]) for line in run["logs"]], [("fell back", "Traceback")])

    def test_the_question_is_only_in_the_detail_and_goes_with_the_chat(self):
        chat, message_id = self.ask("a private question")
        run_id = self.run_with(message_id=message_id)
        self.assertNotIn("a private question", str(self.listed()))
        self.db.delete(chat)
        self.db.commit()
        self.assertIsNone(self.page.get(f"/admin/activity/{run_id}").json()["question"])

    def say(self, chat, role, text, minutes, **fields):
        self.db.add(ChatMessage(conversation_id=chat.id, user_id=self.person.id, role=role, content=text,
                                created_at=datetime.now(timezone.utc) + timedelta(minutes=minutes), **fields))
        self.db.commit()

    def test_the_answer_is_the_reply_to_this_question_only(self):
        chat, message_id = self.ask("first")
        run_id = self.run_with(message_id=message_id)
        answer = lambda: self.page.get(f"/admin/activity/{run_id}").json()["answer"]
        self.assertIsNone(answer())
        self.say(chat, "user", "second", 2)
        self.say(chat, "assistant", "answer to the second", 3)
        self.assertIsNone(answer())  # the first run was stopped
        self.say(chat, "assistant", "answer to the first", 1)
        self.assertEqual(answer(), "answer to the first")
        self.assertNotIn("answer to the first", str(self.listed()))

    def test_an_error_message_is_no_answer(self):
        chat, message_id = self.ask("first")
        run_id = self.run_with(message_id=message_id, status="failed")
        self.say(chat, "assistant", "Error communicating with agent", 1, is_error=True)
        self.assertIsNone(self.page.get(f"/admin/activity/{run_id}").json()["answer"])

    def test_what_an_agent_and_a_call_received_and_gave_is_read_on_demand(self):
        chat, message_id = self.ask("first")
        run_id = self.run_with(("forecasting_analyst", "finished", 0), message_id=message_id)
        step_id = self.db.query(ActivityStep.id).filter(ActivityStep.turn_id == run_id).scalar()
        call = AiCall(user_id=self.person.id, purpose=CHAT, turn_id=run_id, model="m")
        self.db.add(call)
        self.db.flush()
        self.db.add(ActivityStepData(step_id=step_id, message_id=message_id, result={"revenue_cagr_pct": 6.0},
                                     received={"about": "KO, FY2025", "outputs": ["financial_audit", "risk_audit"]}))
        self.db.add(AiCallText(call_id=call.id, message_id=message_id, prompt="a secret plan", reply="{}", created_at=NOW))
        self.db.commit()
        paths = (f"/admin/activity/steps/{step_id}", f"/admin/activity/calls/{call.id}")
        self.assertEqual([self.page.get(path).json() for path in paths], [
            {"about": "KO, FY2025", "agents": ["Financial Auditor", "Risk Analyst"], "result": {"revenue_cagr_pct": 6.0}},
            {"prompt": "a secret plan", "reply": "{}"},
        ])
        self.assertNotIn("a secret plan", self.page.get(f"/admin/activity/{run_id}").text)
        self.assertEqual([self.client(self.person).get(path).status_code for path in paths], [403, 403])
        self.db.delete(chat)
        self.db.commit()
        self.assertEqual([self.page.get(path).json() for path in paths], [None, None])

    def test_an_unknown_run_is_not_found(self):
        self.assertEqual(self.page.get("/admin/activity/nothing").status_code, 404)


class LogListTests(ActivityReportCase):
    def test_the_filters(self):
        self.log("first 100%", level="ERROR", agent="risk_analyst", trace="KeyError: capex", at=NOW - timedelta(minutes=2))
        self.log("second", agent="supervisor", at=NOW - timedelta(minutes=1))
        self.log("of the admin", user_id=self.admin.id)
        self.assertEqual(self.logs(), ["second", "first 100%"])
        self.assertEqual(self.logs(level="ERROR"), ["first 100%"])
        self.assertEqual(self.logs(level="WARNING"), ["second"])
        self.assertEqual(self.logs(agent="supervisor"), ["second"])
        self.assertEqual(self.logs(text="CAPEX"), ["first 100%"])
        self.assertEqual(self.logs(text="0%"), ["first 100%"])
        self.assertEqual(self.logs(text="_"), [])
        self.assertEqual(self.logs(limit=1), ["second"])

    def test_a_line_names_its_run(self):
        run_id = self.run_with(route="financial_audit_only", ticker="BAC")
        self.log("no revenue", run_id)
        line = self.page.get("/admin/logs", params={"user_id": self.person.id}).json()["logs"][0]
        self.assertEqual(line["run"], {"id": run_id, "type": "Financial audit", "ticker": "BAC", "file_name": None})

    def test_a_line_outside_a_run_names_nobody(self):
        self.log("started", user_id=None)
        line = self.page.get("/admin/logs", params={"text": "started"}).json()["logs"][0]
        self.assertEqual((line["person"], line["agent"], line["run"]), (None, None, None))


class AccessTests(ActivityReportCase):
    def test_only_the_admin_may_look(self):
        for path in ("/admin/activity", f"/admin/activity/{self.run_with()}", "/admin/logs"):
            with self.subTest(path):
                self.assertEqual(self.client(self.person).get(path).status_code, 403)
                self.assertEqual(self.page.get(path).status_code, 200)
