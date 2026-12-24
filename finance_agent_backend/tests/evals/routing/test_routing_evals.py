"""The routing eval's own code: the fixed desk, the case file, playing a case, and grading each field."""

import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import patch

from app.agents.specialized.supervisor import SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.filing_resolution import YearReference
from app.agents.specialized.supervisor.modules.session_continuity import SessionFiling, remember_turn
from app.agents.specialized.supervisor.modules.valuation_parameters import InputChange, InputChanges
from evals.routing.cases import (
    ASKS_COMPANY,
    ASKS_INPUT,
    COMPARISON,
    FROM_SAVED,
    GENERAL,
    HELP,
    NOT_COVERED,
    NOT_HELD,
    SEALED_CASES,
    SEALED_YEAR_CASES,
    Case,
    history,
    load_cases,
)
from evals.routing.check import SEALED_PER_GROUP, YEARS_PER_GROUP, problems
from evals.routing.grade import RIGHT, WARNED, WRONG, grade_case
from evals.routing.play import FAILED, inputs_prompt, play, reads_nothing, year_prompt
from evals.routing.world import CATALOG, CHATS, SAVED_REPORTS

DCF, FULL = "dcf_valuation_only", "full_10k_report"


def labels(kind="new_analysis", topic="valuation", ticker="AAPL", year=None, compares=False, sets=False):
    return SupervisorExtraction(
        kind=kind, topic=topic, extracted_ticker=ticker, extracted_year=year, compares_companies=compares,
        sets_valuation_input=sets)


def reads(*changes):
    """The second call's reply: (input, action, number as the model copied it)."""
    found = InputChanges(changes=[InputChange(input=i, action=a, number=n) for i, a, n in changes])
    return lambda prompt: found


def case(text, route, **fields):
    return Case(id="x", group="route", text=text, route=(route,), **fields)


class TestWorld(unittest.TestCase):
    def test_the_chats_hold_what_the_app_itself_would_remember(self):
        for name in ("apple", "apple_9pct_wacc", "apple_9pct_wacc_beta_1.4", "nvidia", "tesla"):
            session = CHATS[name].session
            ticker = session["active_ticker"]
            company, years = CATALOG[ticker]
            written = remember_turn({}, session.get("valuation_overrides", {}),
                                    SessionFiling(ticker, company, SAVED_REPORTS[ticker], list(years)), session["last_query_type"])
            self.assertEqual(session, written, name)

    def test_a_valuation_asked_without_a_company_leaves_the_pending_chat(self):
        asked = CHATS["dcf_8pct_no_company"]
        got = play(case(asked.earlier[0], ASKS_COMPANY), labels(ticker=None, sets=True),
                   reads(("wacc", "set", "8%")))
        self.assertEqual((got.route, got.inputs), (ASKS_COMPANY, {"wacc": 0.08}))
        self.assertEqual(asked.session, remember_turn({}, {"ticker": None, "wacc": 0.08}, pending_report=DCF))

    def test_a_higher_wacc_leaves_the_chat_waiting_for_a_number(self):
        asked = CHATS["apple_asked_which_wacc"]
        found = reads(("wacc", "raise", None))("")
        with patch.object(SupervisorAgent, "_extract_with_llm", return_value=labels(sets=True)), \
                patch.object(SupervisorAgent, "_run_inputs_llm", return_value=found), \
                patch("app.agents.specialized.supervisor.agent_supervisor.load_filing_catalog", return_value=[2026, 2025, 2024]):
            plan = SupervisorAgent().route(asked.earlier[-2], session_state=CHATS["apple"].session)
        self.assertEqual((plan.conversational_response, plan.updated_session_state), (asked.earlier[-1], asked.session))


class TestOpenCases(unittest.TestCase):
    def test_every_expected_answer_can_be_reached_and_no_message_is_copied(self):
        self.assertEqual(problems(load_cases()), [])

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


class TestCheck(unittest.TestCase):
    def test_problems_are_named_by_id_and_field_only(self):
        good = Case(id="s-1", group="route", text="Please value Tesla for me", route=(DCF,), company="TSLA", year=2025)
        self.assertEqual(problems([good]), [])
        self.assertEqual(problems([replace(good, year=2019)]), ["s-1: expected year cannot be reached on the desk"])
        self.assertEqual(problems([replace(good, company="NFLX")]),
                         ["s-1: expected route cannot be reached on the desk"])
        self.assertEqual(problems([good, replace(good, id="s-2", text="please value TESLA for me!")]),
                         ["s-2: almost the same message as s-1"])
        self.assertEqual(problems([good], others=[replace(good, id="open-1")]), ["s-1: almost the same message as open-1"])
        self.assertEqual(problems([replace(good, text="Run a DCF on Apple", company="AAPL", year=2026)]),
                         ["s-1: copied from a prompt"])

    def test_a_missing_year_is_reachable_however_the_message_writes_it(self):
        self.assertEqual(problems([Case(id="s-1", group="year", text="Audit Coke, the year before last", company="KO",
                                        route=("financial_audit_only",), year=2025, asked_year_missing=True)]), [])

    def test_the_sealed_set_is_sound(self):
        sealed = load_cases(SEALED_CASES)  # a failure names ids only
        self.assertEqual(Counter(one.group for one in sealed), SEALED_PER_GROUP)
        self.assertEqual(problems(sealed, load_cases()), [])

    def test_the_sealed_year_set_is_sound(self):
        sealed = load_cases(SEALED_YEAR_CASES)
        self.assertEqual(Counter(one.group for one in sealed), YEARS_PER_GROUP)
        self.assertEqual(problems(sealed, [*load_cases(), *load_cases(SEALED_CASES)]), [])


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


    def test_the_inputs_are_read_only_when_the_message_sets_one(self):
        self.assertIsNone(inputs_prompt(case("Value Apple", DCF), labels()))
        self.assertIn("MESSAGE\nValue Apple at 9%", inputs_prompt(case("Value Apple at 9%", DCF), labels(sets=True)))


    def test_the_year_is_read_only_when_words_can_say_one(self):
        self.assertIsNone(year_prompt(case("Value Apple", DCF), labels()))
        self.assertIn("MESSAGE\nValue Apple on last year", year_prompt(case("Value Apple on last year", DCF), labels()))


class TestGrade(unittest.TestCase):
    def _grade(self, one, reply, *read):
        return {name: grade.verdict for name, grade in grade_case(one, play(one, reply, *read)).items()}

    def test_each_field_fails_on_its_own(self):
        one = case("Value Tesla", DCF, company="TSLA", year=2025)
        self.assertEqual(self._grade(one, labels(ticker="TSLA")), {"company": RIGHT, "year": RIGHT, "route": RIGHT})
        self.assertEqual(self._grade(one, labels(ticker="PFE"))["company"], WRONG)
        self.assertEqual(self._grade(replace(one, year=2024), labels(ticker="TSLA"))["year"], WRONG)
        self.assertEqual(self._grade(one, labels(ticker="TSLA", topic="risks"))["route"], WRONG)

    def test_a_message_sent_to_no_filing_is_only_the_routes_mistake(self):
        one = case("Value Tesla", DCF, company="TSLA", year=2025)
        self.assertEqual(self._grade(one, labels("greeting_or_help", "other", None)), {"route": WRONG})
        self.assertEqual(self._grade(one, labels(ticker=None)), {"company": WRONG, "route": WRONG})

    def test_a_missing_year_must_be_told(self):
        one = case("Audit KO, one year before the newest", "financial_audit_only", company="KO", year=2025, asked_year_missing=True)

        def verdict(one, ticker, back):
            read_year = YearReference(used_for="which_report", counted_from="newest", years_back=back)
            return self._grade(one, labels(topic="financials", ticker=ticker), reads_nothing, lambda prompt: read_year)["year"]

        self.assertEqual((verdict(one, "KO", 1), verdict(one, "KO", 2)), (RIGHT, WRONG))
        newest = case("Audit the latest Apple", "financial_audit_only", company="AAPL", year=2026)
        self.assertEqual((verdict(newest, "AAPL", 0), verdict(newest, "AAPL", 9)), (RIGHT, WRONG))  # told a year is missing

    def test_inputs_are_right_warned_or_wrong(self):
        def verdict(text, expected, warn=(), **read):
            one = case(text, DCF, company="AAPL", year=2026, inputs=expected, warn=warn)
            changes = [(name, "set", number) for name, number in read.items()]
            return self._grade(one, labels(sets=bool(read)), reads(*changes)).get("inputs")

        self.assertEqual(verdict("Use a 9% WACC", {"wacc": 0.09}, wacc="9%"), RIGHT)
        self.assertEqual(verdict("Not 8% but a 9% WACC", {"wacc": 0.09}, wacc="8%"), WRONG)
        self.assertEqual(verdict("Use a 9% WACC", {"wacc": 0.09}), WRONG)  # dropped in silence
        self.assertEqual(verdict("Use a 26% WACC", {"wacc": 0.26}, wacc="26%"), WARNED)
        self.assertEqual(verdict("Use a 26% WACC", {}, warn=("wacc",), wacc="26%"), RIGHT)
        self.assertEqual(verdict("Use a 26% WACC", {}, warn=("wacc",)), WRONG)
        self.assertIsNone(verdict("Value Apple", None))
        self.assertEqual(verdict("Why a 9% WACC?", None, wacc="9%"), WRONG)  # nobody set it

    def test_asking_for_the_number_is_told_but_not_right(self):
        unread = labels(sets=True), reads(("wacc", "set", None))
        for chat in ("apple", "apple_9pct_wacc"):
            one = case("Make the WACC 10%", DCF, chat=chat, company="AAPL", year=2025, inputs={"wacc": 0.10})
            self.assertEqual(self._grade(one, *unread), {"company": RIGHT, "route": WRONG, "inputs": WARNED})
        self.assertEqual(self._grade(replace(one, route=(ASKS_INPUT,), year=None, inputs={"wacc": 0.09}), *unread),
                         {"company": RIGHT, "route": RIGHT, "inputs": RIGHT})

    def test_a_reset_that_does_nothing_is_wrong(self):
        one = case("Reset to CAPM", DCF, chat="apple_9pct_wacc", company="AAPL", year=2025, inputs={})
        self.assertEqual(self._grade(one, labels())["inputs"], WRONG)
        self.assertEqual(self._grade(one, labels(sets=True), reads(("all", "clear", None)))["inputs"], RIGHT)


if __name__ == "__main__":
    unittest.main()
