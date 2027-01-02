"""The admin's usage report: every breakdown adds up, and days follow the reader's clock (real PostgreSQL, nothing paid)."""

import unittest
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

from app.agents.pipeline.routes import ROUTES
from app.models import AiCall
from app.services.ai_usage import CHAT, TEST, UPLOAD
from app.services.usage_report import FULL_REPORT, ROUTE_NAMES, STOPPED_EARLY, Period, latest_runs, usage_of
from tests.auth.test_gateway_keys import GatewayKeyCase

# Years before the first real call, so that no other row falls into the period
TODAY = date(2001, 3, 10)
NOON = datetime(2001, 3, 10, 12, tzinfo=timezone.utc)


class UsageCase(GatewayKeyCase):
    def setUp(self):
        super().setUp()
        self.other = self.add("other")

    def call(self, turn, cost, user=None, at=NOON, purpose=CHAT, route=FULL_REPORT, ticker="KO", agent="risk_analyst"):
        self.db.add(AiCall(user_id=(user or self.person).id, purpose=purpose, turn_id=turn, route=route, ticker=ticker,
                           agent=agent, model="m", cost_usd=None if cost is None else Decimal(cost), created_at=at))
        self.db.commit()

    def usage(self, days=7, zone="UTC", user=None, today=TODAY):
        return usage_of(self.db, Period(today, days, ZoneInfo(zone)), user and user.id)

    def runs(self, limit=20, user=None):
        return latest_runs(self.db, Period(TODAY, 7, ZoneInfo("UTC")), user and user.id, limit)


class UsageReportTests(UsageCase):
    def fill(self):
        self.call("report", "0.02", agent="financial_auditor")
        self.call("report", "0.005")
        self.call("question", "0.001", route="conversational", agent="supervisor", at=NOON - timedelta(days=2))
        self.call("upload", "0.002", self.other, purpose=UPLOAD, route=None, agent="ingestion")
        self.call("stopped", "0.0003", self.other, route=None, ticker=None, agent=None)

    def test_every_breakdown_adds_up_to_the_total(self):
        self.fill()
        for user, spent in ((None, 0.0283), (self.person, 0.026), (self.other, 0.0023)):
            usage = self.usage(user=user)
            with self.subTest(user and user.email):
                self.assertAlmostEqual(usage["totals"]["spent_usd"], spent, 10)
                for part in ("days", "types", "agents"):
                    self.assertAlmostEqual(sum(row["cost_usd"] for row in usage[part]), spent, 10, part)
                self.assertAlmostEqual(sum(row["cost_usd"] for row in usage["people"]), 0.0283, 10)

    def test_a_paid_eval_shows_as_a_test_run(self):
        self.call("eval", "0.004", purpose=TEST, route=None, agent="financial_auditor")
        self.assertEqual([(row["name"], row["runs"]) for row in self.usage()["types"]], [("Test run", 1)])
        self.assertEqual(self.runs()["runs"][0]["type"], "Test run")

    def test_failed_calls_change_no_number(self):
        self.fill()
        before, runs = self.usage(), self.runs()
        for turn in ("report", "nothing but failures"):
            self.db.add(AiCall(user_id=self.person.id, purpose=CHAT, turn_id=turn, model="m", error="HTTP 500", created_at=NOON))
        self.db.commit()
        self.assertEqual((self.usage(), self.runs()), (before, runs))

    def test_the_names_and_the_counts_of_runs(self):
        self.fill()
        usage = self.usage()
        self.assertEqual([(row["name"], row["runs"]) for row in usage["types"]],
                         [("Full 10-K report", 1), ("Upload", 1), ("Question", 1), (STOPPED_EARLY, 1)])
        self.assertEqual([row["name"] for row in usage["agents"]],
                         ["Financial Auditor", "Risk Analyst", "Filing upload", "Supervisor", "Other"])
        self.assertEqual([(row["name"], row["runs"]) for row in usage["people"]],
                         [(self.person.email, 2), (self.other.email, 2)])
        self.assertEqual((usage["totals"]["chats"], usage["totals"]["people"]), (3, 2))
        self.assertEqual(usage["totals"]["average_full_report_usd"], 0.025)

    def test_the_total_is_what_the_users_page_shows_as_spent(self):
        self.call("a", "0.0123456789", at=datetime.now(timezone.utc))
        self.call("b", "0.0000000001", at=datetime.now(timezone.utc) - timedelta(days=3))
        client = self.client(self.admin)
        spent = next(u["spent_usd"] for u in client.get("/admin/users").json() if u["id"] == self.person.id)
        usage = client.get("/admin/usage", params={"user_id": self.person.id, "time_zone": "Asia/Calcutta"}).json()
        self.assertEqual((spent, usage["totals"]["spent_usd"]), (0.012345679, 0.012345679))
        self.assertEqual(len(usage["days"]), 30)

    def test_midnight_is_the_readers_midnight(self):
        # India is 5.5 hours ahead: its 10 March begins at 18:30 UTC on the 9th
        midnight = datetime(2001, 3, 9, 18, 30, tzinfo=timezone.utc)
        self.call("before", "1", at=midnight - timedelta(seconds=1))
        self.call("after", "2", at=midnight)
        days = lambda zone: [(row["day"], row["cost_usd"]) for row in self.usage(2, zone)["days"]]
        self.assertEqual(days("Asia/Calcutta"), [("2001-03-09", 1.0), ("2001-03-10", 2.0)])
        self.assertEqual(days("UTC"), [("2001-03-09", 3.0), ("2001-03-10", 0.0)])

    def test_a_day_of_23_hours_keeps_its_own_calls(self):
        # Berlin lost an hour on 25 March 2001
        self.call("sunday", "1", at=datetime(2001, 3, 25, 21, 59, tzinfo=timezone.utc))
        self.call("monday", "2", at=datetime(2001, 3, 25, 22, 0, tzinfo=timezone.utc))
        days = self.usage(2, "Europe/Berlin", today=date(2001, 3, 26))["days"]
        self.assertEqual([row["cost_usd"] for row in days], [1.0, 2.0])

    def test_a_run_across_midnight_counts_once_on_the_day_it_started(self):
        self.call("late", "1", at=datetime(2001, 3, 9, 23, 59, tzinfo=timezone.utc))
        self.call("late", "2", at=datetime(2001, 3, 10, 0, 1, tzinfo=timezone.utc))
        self.assertEqual([(row["runs"], row["cost_usd"]) for row in self.usage(2)["days"]], [(1, 3.0), (0, 0.0)])

    def test_an_empty_period_has_all_its_days_and_no_average(self):
        usage = self.usage()
        self.assertEqual(usage["totals"], {"spent_usd": 0.0, "chats": 0, "average_full_report_usd": None, "people": 0})
        self.assertEqual((len(usage["days"]), usage["days"][0]["day"], usage["days"][-1]["day"]), (7, "2001-03-04", "2001-03-10"))
        self.assertEqual((usage["people"], usage["types"], usage["agents"]), ([], [], []))
        self.assertEqual(self.runs(), {"total": 0, "runs": []})

    def test_a_call_without_a_stated_cost_is_counted_and_named(self):
        self.call("a", None)
        usage = self.usage()
        self.assertEqual((usage["totals"]["spent_usd"], usage["totals"]["chats"], usage["calls_without_cost"]), (0.0, 1, 1))

    def test_every_report_type_has_a_name(self):
        self.assertLessEqual(set(ROUTES), set(ROUTE_NAMES))


class LatestRunsTests(UsageCase):
    def test_the_newest_come_first_each_run_once(self):
        for number in range(3):
            for part in range(2):
                self.call(f"run-{number}", "0.5", at=NOON + timedelta(minutes=10 * number + part))
        self.call("theirs", "0.1", self.other, at=NOON - timedelta(hours=1))
        listed = self.runs(limit=2)
        self.assertEqual((listed["total"], [run["id"] for run in listed["runs"]]), (4, ["run-2", "run-1"]))
        self.assertEqual(listed["runs"][0], {"id": "run-2", "at": "2001-03-10T12:20:00+00:00", "person": self.person.email,
                                             "type": "Full 10-K report", "ticker": "KO", "cost_usd": 1.0})
        self.assertEqual([run["id"] for run in self.runs(user=self.other)["runs"]], ["theirs"])

    def test_an_unknown_time_zone_or_period_is_refused(self):
        client = self.client(self.admin)
        for zone in ("Nowhere/Town", "../../etc/passwd", "", "Europe"):
            with self.subTest(zone):
                self.assertEqual(client.get("/admin/usage", params={"time_zone": zone}).status_code, 400)
        self.assertEqual(client.get("/admin/usage/runs", params={"days": 0}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
