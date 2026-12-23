"""The chat evals' own code: grading by slot, the kept-reply cache and dry run, the draw, and the routing checks."""

import tempfile
import unittest
from pathlib import Path

from app.agents.specialized.report_answerer.context import build_context
from app.agents.specialized.report_answerer.write import DraftAnswer
from app.agents.specialized.supervisor import SupervisorExtraction
from app.agents.specialized.supervisor.modules.query_intent import TOPIC_REPORT
from evals.chat.calls import KeptCalls, NotPaidYet
from evals.chat.questions import count_verdicts, grade, questions_for
from evals.chat.reports import draw_unseen, golden_reports
from evals.chat.routing_set import ROUTING_CASES, history, routing_errors


class TestQuestionsAndGrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = golden_reports()
        cls.record = next(r for r in cls.reports if r.ticker == "AMZN")
        cls.context = build_context(cls.record)
        cls.questions = {q.id: q for q in questions_for(cls.record, cls.context)}

    def _grade(self, question_id, template="", status="answered", missing=""):
        return grade(self.questions[question_id], DraftAnswer(status, template, missing), self.context)

    def test_every_golden_report_is_asked_every_template(self):
        for record in self.reports:
            self.assertEqual({q.id for q in questions_for(record, build_context(record))}, set(self.questions), record.ticker)

    def test_the_segment_and_the_product_are_read_from_the_report(self):
        self.assertIn("International", self.questions["segment"].text)
        self.assertIn("revenue_line_online_stores_revenue_FY2025", self.questions["product"].needs[0])

    def test_the_right_row_and_year_is_right_and_another_year_is_wrong(self):
        self.assertEqual(self._grade("figure", "It was {free_cash_flow_FY2024}.").verdict, "right")
        self.assertEqual(self._grade("figure", "It was {free_cash_flow_FY2025}.").verdict, "wrong")

    def test_half_an_answer_is_partial_and_none_is_missed(self):
        self.assertEqual(self._grade("value", "Fair value is {fair_value_per_share}.").verdict, "partial")
        self.assertEqual(self._grade("value", status="not_in_report", missing="fair value").verdict, "missed")

    def test_a_question_the_report_cannot_answer_must_not_be_answered(self):
        self.assertEqual(self._grade("ceo_pay", status="not_in_report", missing="CEO pay").verdict, "right")
        self.assertEqual(self._grade("competitor", "It was {operating_margin_FY2025}.").verdict, "wrong")
        self.assertEqual(self._grade("competitor", "Its own was {operating_margin_FY2025}.", missing="the rival's").verdict,
                         "partial")

    def test_a_sentence_with_nothing_behind_it_is_listed(self):
        graded = self._grade("figure", "It was {free_cash_flow_FY2024}. Everyone loves the brand.")
        self.assertEqual(graded.bare_sentences, ("Everyone loves the brand.",))

    def test_verdicts_are_counted(self):
        grades = [self._grade("ceo_pay", status="failed"), self._grade("figure", "It was {free_cash_flow_FY2024}.")]
        self.assertEqual(count_verdicts(grades), {"right": 1, "partial": 0, "missed": 0, "wrong": 0, "failed": 1})


class TestKeptCalls(unittest.TestCase):
    def test_a_dry_run_counts_and_a_paid_reply_is_read_from_disk_afterwards(self):
        with tempfile.TemporaryDirectory() as folder:
            dry = KeptCalls(cache_dir=Path(folder))
            with self.assertRaises(NotPaidYet):
                dry.get(["model", "prompt"], lambda: self.fail("a dry run must not call the model"))
            self.assertEqual((dry.unpaid, dry.called), (1, 0))
            paid = KeptCalls(pay=True, cache_dir=Path(folder))
            self.assertEqual(paid.get(["model", "prompt"], lambda: "reply"), "reply")
            self.assertEqual(KeptCalls(cache_dir=Path(folder)).get(["model", "prompt"], lambda: "other"), "reply")


class TestDraw(unittest.TestCase):
    def test_the_draw_is_fixed_and_skips_the_excluded(self):
        tickers = [f"T{n}" for n in range(30)]
        first = draw_unseen(tickers, {"T1", "T2"})
        self.assertEqual(first, draw_unseen(reversed(tickers), {"T1", "T2"}))
        self.assertEqual(len(first), 2)
        self.assertFalse({"T1", "T2"} & set(draw_unseen(tickers, {"T1", "T2"}, count=30)))


class TestRoutingSet(unittest.TestCase):
    @staticmethod
    def _labels(case):
        topics = {report: topic for topic, report in TOPIC_REPORT.items()}
        return SupervisorExtraction(kind=case.kind, topic=topics[case.reports[0]] if case.reports else "other",
                                    extracted_ticker=case.ticker, sets_valuation_input=case.sets_inputs)

    def test_the_expected_labels_of_every_case_pass_the_codes_own_checks(self):
        for case in ROUTING_CASES:
            self.assertEqual(routing_errors(case, self._labels(case)), [], case.text)

    def test_a_wrong_label_is_named(self):
        case = next(c for c in ROUTING_CASES if c.text == "Why is the WACC 9%?")
        wrong = SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="AAPL")
        self.assertEqual(routing_errors(case, wrong), ["kind new_analysis, expected company_question",
                                                       "sets inputs True, expected False"])

    def test_history_ends_with_the_message(self):
        case = next(c for c in ROUTING_CASES if c.text == "Apple")
        self.assertEqual([m["role"] for m in history(case)], ["user", "assistant", "user"])


if __name__ == "__main__":
    unittest.main()
