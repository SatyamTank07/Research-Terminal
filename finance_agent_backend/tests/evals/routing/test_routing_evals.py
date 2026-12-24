"""The routing eval's own code: the fixed desk, the case file, playing a case, and grading each field."""

import json
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.supervisor import SupervisorExtraction
from app.agents.specialized.supervisor.modules.query_intent import TOPIC_REPORT
from app.agents.specialized.supervisor.modules.session_continuity import SessionFiling, remember_turn
from evals.routing.cases import (
    ASKS_COMPANY,
    COMPARISON,
    FROM_SAVED,
    GENERAL,
    HELP,
    NOT_COVERED,
    NOT_HELD,
    REPORTS,
    Case,
    history,
    load_cases,
)
from evals.routing.grade import RIGHT, WARNED, WRONG, grade_case
from evals.routing.play import FAILED, play
from evals.routing.world import CATALOG, CHATS, SAVED_REPORTS

DCF, FULL = "dcf_valuation_only", "full_10k_report"


def labels(kind="new_analysis", topic="valuation", ticker="AAPL", year=None, sets=False, compares=False):
    return SupervisorExtraction(kind=kind, topic=topic, extracted_ticker=ticker, extracted_year=year,
                                sets_valuation_input=sets, compares_companies=compares)


def perfect_labels(case):
    """What a faultless routing call would return for the case."""
    topics = {report: topic for topic, report in TOPIC_REPORT.items()}
    route = case.route[0]
    if route in REPORTS:
        year = None if case.asked_year_missing else case.year  # the code reads the missing year from the message
        return labels(topic=topics[route], ticker=case.company, year=year, sets=bool(case.inputs))
    if route == ASKS_COMPANY:
        return labels(ticker=None)
    if route == COMPARISON:
        return labels("company_question", compares=True)
    if route in (GENERAL, HELP):
        return labels("general_question" if route == GENERAL else "greeting_or_help", "other", None)
    topic = "other" if route == NOT_COVERED else "whole_company"
    return labels("company_question", topic, case.company)


def case(text, route, **fields):
    return Case(id="x", group="route", text=text, route=(route,), **fields)


class TestWorld(unittest.TestCase):
    def test_the_chats_hold_what_the_app_itself_would_remember(self):
        for name in ("apple", "apple_9pct_wacc", "nvidia", "tesla"):
            session = CHATS[name].session
            ticker = session["active_ticker"]
            company, years = CATALOG[ticker]
            written = remember_turn({}, session.get("valuation_overrides", {}),
                                    SessionFiling(ticker, company, SAVED_REPORTS[ticker], list(years)), session["last_query_type"])
            self.assertEqual(session, written, name)

    def test_a_valuation_asked_without_a_company_leaves_the_pending_chat(self):
        asked = CHATS["dcf_8pct_no_company"]
        got = play(case(asked.earlier[0], ASKS_COMPANY), labels(ticker=None, sets=True))
        self.assertEqual((got.route, got.inputs), (ASKS_COMPANY, {"wacc": 0.08}))
        self.assertEqual(asked.session, remember_turn({}, {"ticker": None, "wacc": 0.08}, pending_report=DCF))


class TestOpenCases(unittest.TestCase):
    def test_every_expected_answer_can_be_reached_on_the_desk(self):
        for one in load_cases():
            grades = grade_case(one, play(one, perfect_labels(one)))
            for name in ("company", "year", "route"):
                if name in grades:
                    self.assertEqual(grades[name].verdict, RIGHT, f"{one.id} {name}: {grades[name].detail}")

    def test_no_message_is_copied_from_the_router_prompt(self):
        def words(text):
            return " ".join(re.findall(r"[a-z0-9%]+", text.lower()))

        prompt = words(render_prompt("supervisor", "prompt_supervisor.j2", active_session=CHATS["apple"].session))
        copied = [c.id for c in load_cases() if len(c.text.split()) > 2 and words(c.text) in prompt]
        self.assertEqual(copied, [])

    def test_a_bad_file_is_refused_by_id_without_showing_the_message(self):
        good = {"id": "a-1", "group": "route", "text": "SECRET", "route": [HELP]}
        for change in ({"route": ["nowhere"]}, {"company": "AAPL"}, {"inputs": {"tax": 1}}, {"colour": "red"},
                       {"route": [FULL], "company": "AAPL"}, {"chat": "none"}, {"warn": ["wacc"]}):
            with tempfile.TemporaryDirectory() as folder, self.subTest(change):
                path = Path(folder) / "cases.json"
                path.write_text(json.dumps([{**good, **change}]))
                with self.assertRaisesRegex(ValueError, "a-1") as raised:
                    load_cases(path)
                self.assertNotIn("SECRET", str(raised.exception))
                path.write_text(json.dumps([good, good]))
                with self.assertRaisesRegex(ValueError, "used twice: a-1"):
                    load_cases(path)

    def test_the_history_ends_with_the_message(self):
        messages = history(case("Apple", DCF, chat="dcf_8pct_no_company"))
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "Apple")


class TestPlay(unittest.TestCase):
    def test_a_question_uses_the_saved_report_only_when_it_covers_the_year(self):
        question = labels("company_question", "financials")
        self.assertEqual(play(case("What is its debt?", FROM_SAVED, chat="apple"), question).route, FROM_SAVED)
        newer = play(case("What is Apple's debt?", FROM_SAVED), question)  # another chat's report is not on the latest 10-K
        self.assertEqual((newer.route, newer.year), ("financial_audit_only", 2026))

    def test_the_fixed_replies_are_told_apart(self):
        for expected, reply in (
            (NOT_HELD, labels(ticker="NFLX")), (NOT_COVERED, labels("company_question", "other")),
            (COMPARISON, labels("company_question", compares=True)), (HELP, labels("greeting_or_help", "other", None)),
            (GENERAL, labels("general_question", "other", None)), (ASKS_COMPANY, labels(ticker=None)), (FAILED, None),
        ):
            self.assertEqual(play(case("x", expected), reply).route, expected)

    def test_the_date_is_fixed(self):
        text = "DCF through 2027"  # next year on the desk, so a horizon and not a filing, whatever today is
        got = play(case(text, DCF), labels())
        self.assertEqual((got.year, got.told_year_missing), (2026, False))
        from app.agents.specialized.supervisor.modules.filing_resolution import calculate
        self.assertIs(calculate.date, date)  # put back after the case


class TestGrade(unittest.TestCase):
    def _grade(self, one, reply):
        return {name: grade.verdict for name, grade in grade_case(one, play(one, reply)).items()}

    def test_each_field_fails_on_its_own(self):
        one = case("Value Tesla", DCF, company="TSLA", year=2025)
        self.assertEqual(self._grade(one, labels(ticker="TSLA")), {"company": RIGHT, "year": RIGHT, "route": RIGHT})
        self.assertEqual(self._grade(one, labels(ticker="PFE"))["company"], WRONG)
        self.assertEqual(self._grade(one, labels(ticker="TSLA", year=2024))["year"], WRONG)
        self.assertEqual(self._grade(one, labels(ticker="TSLA", topic="risks"))["route"], WRONG)

    def test_a_message_sent_to_no_filing_is_only_the_routes_mistake(self):
        one = case("Value Tesla", DCF, company="TSLA", year=2025)
        self.assertEqual(self._grade(one, labels("greeting_or_help", "other", None)), {"route": WRONG})
        self.assertEqual(self._grade(one, labels(ticker=None)), {"company": WRONG, "route": WRONG})

    def test_a_missing_year_must_be_told(self):
        one = case("Audit KO for 2024", "financial_audit_only", company="KO", year=2025, asked_year_missing=True)
        self.assertEqual(self._grade(one, labels(topic="financials", ticker="KO", year=2024))["year"], RIGHT)
        self.assertEqual(self._grade(one, labels(topic="financials", ticker="KO", year=2023))["year"], WRONG)
        horizon = case("Forecast Apple to 2030", DCF, company="AAPL", year=2026)
        self.assertEqual(self._grade(horizon, labels(year=2030))["year"], WRONG)

    def test_inputs_are_right_warned_or_wrong(self):
        def verdict(text, reply=labels(sets=True), **fields):
            return self._grade(case(text, DCF, company="AAPL", year=2026, **fields), reply).get("inputs")

        self.assertEqual(verdict("Use a 9% WACC", inputs={"wacc": 0.09}), RIGHT)
        self.assertEqual(verdict("Use a 9% WACC", inputs={"wacc": 0.08}), WRONG)
        self.assertEqual(verdict("Use 9 percent as the discount rate", inputs={"wacc": 0.09}), WRONG)  # dropped in silence
        self.assertEqual(verdict("Use a 26% WACC", inputs={"wacc": 0.26}), WARNED)
        self.assertEqual(verdict("Use a 26% WACC", inputs={}, warn=("wacc",)), RIGHT)
        self.assertEqual(verdict("Use a high WACC", inputs={}, warn=("wacc",)), WRONG)
        self.assertIsNone(verdict("Value Apple"))
        self.assertEqual(verdict("Why a 9% WACC?"), WRONG)  # nobody set it

    def test_a_reset_that_does_nothing_is_wrong(self):
        one = case("Reset to CAPM", DCF, chat="apple_9pct_wacc", company="AAPL", year=2025, inputs={})
        self.assertEqual(self._grade(one, labels(sets=True))["inputs"], WRONG)


if __name__ == "__main__":
    unittest.main()
