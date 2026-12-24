"""The routing runner: one call per run, a dry run that pays nothing, joined runs, pass marks, and a sealed report."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from app.agents.specialized.supervisor import SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.filing_resolution import YearReference
from app.agents.specialized.supervisor.modules.valuation_parameters import InputChange, InputChanges
from evals.chat.calls import KeptCalls
from evals.routing import run as runner
from evals.routing.cases import Case
from evals.routing.grade import RIGHT, WARNED, WRONG, FieldGrade
from evals.routing.score import changes, score, to_baseline, worst_of

CASE = Case(id="r-1", group="route", text="SECRET Tesla please", route=("dcf_valuation_only",), company="TSLA", year=2025)


def labels(ticker="TSLA", sets=False):
    return SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker=ticker, sets_valuation_input=sets)


class TestRuns(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.traces = []
        patcher = patch.object(runner, "traced", lambda name, call: self.traces.append(name) or call(None))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _grade(self, runs, *replies, pay=True):
        calls = KeptCalls(pay=pay, cache_dir=self.folder)
        with patch.object(runner, "WORKERS", 1), \
                patch.object(SupervisorAgent, "_extract_with_llm", side_effect=list(replies)) as model:
            return runner.grade_all([CASE], runs, calls), calls, model.call_count

    def test_a_dry_run_calls_nothing_and_counts_every_run(self):
        graded, calls, asked = self._grade(3, pay=False)
        self.assertEqual((graded.cases, calls.unpaid, asked), ({}, 3, 0))

    def test_every_run_is_a_call_of_its_own_and_is_kept(self):
        self.assertEqual(self._grade(3, labels(), labels(), labels())[2], 3)
        graded, calls, asked = self._grade(3, pay=False)
        self.assertEqual((len(graded.cases), calls.kept, asked), (1, 3, 0))

    def test_one_wrong_run_makes_the_case_wrong_and_unsteady(self):
        graded, _, _ = self._grade(3, labels(), labels("PFE"), labels())
        self.assertEqual(graded.cases["r-1"]["company"], FieldGrade(WRONG, "PFE, expected TSLA"))
        self.assertEqual(graded.unsteady, ["r-1"])

    def test_a_message_that_sets_an_input_pays_for_a_second_call_that_is_kept_too(self):
        one = replace(CASE, text="Value Tesla at a 9% WACC", inputs={"wacc": 0.09})
        found = InputChanges(changes=[InputChange(input="wacc", action="set", number="9%")])

        def grade(pay, *read):
            calls = KeptCalls(pay=pay, cache_dir=self.folder)
            with patch.object(runner, "WORKERS", 1), patch.object(SupervisorAgent, "_run_inputs_llm", side_effect=list(read)), \
                    patch.object(SupervisorAgent, "_extract_with_llm", side_effect=[labels(sets=True)]):
                return runner.grade_all([one], 1, calls), calls

        failed, _ = grade(True, RuntimeError("down"))
        self.assertEqual((len(failed.errors), failed.cases["r-1"]["inputs"].verdict), (1, WARNED))  # the app asks
        unpaid, calls = grade(False)
        self.assertEqual((unpaid.cases, calls.unpaid, calls.kept), ({}, 1, 1))
        self.assertEqual(grade(True, found)[0].cases["r-1"]["inputs"].verdict, RIGHT)
        kept, calls = grade(False)
        self.assertEqual((kept.cases["r-1"]["inputs"].verdict, calls.kept), (RIGHT, 2))
        self.assertEqual(self.traces, ["routing r-1 run 1", "inputs r-1 run 1", "inputs r-1 run 1"])

    def test_a_year_said_in_words_pays_for_a_call_too(self):
        one = replace(CASE, text="Value Tesla on last year's 10-K")
        calls = KeptCalls(pay=True, cache_dir=self.folder)
        with patch.object(runner, "WORKERS", 1), patch.object(SupervisorAgent, "_extract_with_llm", side_effect=[labels()]), \
                patch.object(SupervisorAgent, "_run_year_llm", side_effect=[YearReference(used_for="which_report", counted_from="newest", years_back=1)]):
            graded = runner.grade_all([one], 1, calls)
        self.assertEqual(graded.cases["r-1"]["year"], FieldGrade(WRONG, "FY2024, expected FY2025"))
        self.assertEqual(self.traces, ["routing r-1 run 1", "year r-1 run 1"])

    def test_a_failed_call_is_graded_as_the_app_would_answer_and_not_kept(self):
        graded, _, _ = self._grade(2, labels(), RuntimeError("gateway down"))
        self.assertEqual((len(graded.errors), graded.cases["r-1"]["route"].verdict), (1, WRONG))
        self.assertEqual(self._grade(2, labels())[0].errors, [])  # only the failed run is asked again

    def test_when_no_call_gets_through_the_reason_is_shown_and_nothing_is_scored(self):
        graded, _, _ = self._grade(2, RuntimeError("no credit: SECRET"), RuntimeError("no credit: SECRET"))
        self.assertEqual(runner.report(graded, [CASE], sealed=False),
                         ["0 of 1 cases graded.", "FAILED CALLS: 2 x RuntimeError: no credit: SECRET"])
        self.assertEqual(runner.report(graded, [CASE], sealed=True), ["0 of 1 cases graded.", "FAILED CALLS: 2 x RuntimeError"])

    def test_the_message_is_never_in_a_trace_name_or_a_sealed_report(self):
        graded, _, _ = self._grade(1, labels("PFE"))
        self.assertEqual(self.traces, ["routing r-1 run 1"])
        with patch.object(runner, "BASELINE", self.folder / "none.json"):
            sealed, shown = ("\n".join(runner.report(graded, [CASE], sealed)) for sealed in (True, False))
        self.assertIn("company  0 of 1 right (0.0%), 1 wrong  FAIL", sealed)
        self.assertNotIn("SECRET", sealed)
        self.assertNotIn("r-1", sealed)
        self.assertIn("SECRET Tesla please", shown)


class TestScore(unittest.TestCase):
    @staticmethod
    def _score(field, *verdicts):
        cases = {str(n): {field: FieldGrade(verdict)} for n, verdict in enumerate(verdicts)}
        return next(s for s in score(cases) if s.field == field)

    def test_the_worst_run_counts(self):
        runs = [{"inputs": FieldGrade(RIGHT)}, {"inputs": FieldGrade(WARNED)}, {}]
        self.assertEqual(worst_of(runs), {"inputs": FieldGrade(WARNED)})

    def test_the_pass_marks(self):
        self.assertTrue(self._score("route", *[RIGHT] * 19, WRONG).passed)
        self.assertFalse(self._score("route", *[RIGHT] * 18, WRONG, WRONG).passed)
        self.assertFalse(self._score("company", *[RIGHT] * 99, WRONG).passed)
        self.assertTrue(self._score("inputs", *[RIGHT] * 19, WARNED).passed)
        self.assertFalse(self._score("inputs", *[RIGHT] * 99, WRONG).passed)
        self.assertFalse(self._score("year").passed)  # nothing graded proves nothing

    def test_the_baseline_names_what_changed(self):
        good, bad = {"route": FieldGrade(RIGHT)}, {"route": FieldGrade(WRONG, "help, expected x")}
        baseline = to_baseline({"a": bad, "b": good, "c": bad}, "model", 3)
        self.assertEqual(baseline["scores"]["route"], {"graded": 3, "right": 1, "wrong": 2})
        self.assertEqual(changes({"a": good, "b": bad}, baseline), ["NEW MISS b route", "FIXED a route"])


if __name__ == "__main__":
    unittest.main()
