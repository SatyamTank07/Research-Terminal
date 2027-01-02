"""Layers 5-6 wired: review_filing over one filing, extract_tagged(layers=6), and what the provenance records."""

import json
import unittest
from unittest.mock import patch

from app.agents.specialized.financial_auditor.context import tagged
from app.agents.specialized.financial_auditor.context.tagged.adapter import _fillable
from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.confidence import NOT_RUN, question_id
from app.agents.specialized.financial_auditor.context.tagged.options import build_options
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.review import review_filing
from app.services.ai_gateway import ChoiceAnswer, DecisionError
from tests.financial_auditor.context.tagged.trees import PERIOD_END, make_tree

IS = "income_statement"
P = PERIOD_END
REVENUE, COST, GROSS = ("revenue", P), ("cost_of_revenue", P), ("gross_profit", P)


def tree():
    return make_tree({IS: [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600),
                           ("GrossProfit", 400), ("OperatingExpenses", 100)]},
                     chunk_markdown={IS: "| Revenues | 1,000 |"})


def results(filing):
    return resolve_filing(filing, (P,), backup_candidates)


def ours_by_question():
    filing = tree()
    return {question_id(*key): o.ours_id for key, o in build_options(filing, results(filing)).items()}


def confident_except(doubted):
    """A fake confidence client: our pick at 0.99 on top, except the doubted fields at 0.2."""
    ours = ours_by_question()

    def client(model, text, questions, *, cache_dir=None):
        out = {}
        for q in questions:
            p = 0.2 if any(q.id == question_id(*key) for key in doubted) else 0.99
            out[q.id] = ChoiceAnswer(q.id, {ours[q.id]: p}, ours[q.id])
        return out
    return client


def llm_choosing(choices):
    def llm(model, prompt, **kwargs):
        return json.dumps({"answers": [{"id": question_id(*key), "choice": c, "reason": "r"}
                                       for key, c in choices.items()]})
    return llm


def failing_client(model, text, questions, *, cache_dir=None):
    raise DecisionError("down")


def no_llm(model, prompt, **kwargs):
    raise AssertionError("the decision step must not be called")


class ReviewFilingTests(unittest.TestCase):
    def test_flagged_picks_go_to_the_decision_and_the_rest_stay(self):
        filing = tree()
        before = results(filing)
        after = review_filing(filing, before, client=confident_except({REVENUE}),
                              llm=llm_choosing({REVENUE: "gap"}))
        self.assertEqual(after[REVENUE].status, Status.GAP_LOW_CONFIDENCE)
        self.assertEqual(after[REVENUE].review.decision, "gap")
        self.assertEqual(after[REVENUE].review.flag, "below cut-off")
        self.assertEqual(after[COST].value, before[COST].value)
        self.assertIsNone(after[COST].review.decision)
        self.assertIsNone(after[COST].review.flag)

    def test_a_kept_pick_says_kept(self):
        filing = tree()
        before = results(filing)
        ours = ours_by_question()[question_id(*REVENUE)]
        after = review_filing(filing, before, client=confident_except({REVENUE}), llm=llm_choosing({REVENUE: ours}))
        self.assertEqual(after[REVENUE].status, Status.PICKED)
        self.assertEqual(after[REVENUE].review.decision, "kept")

    def test_a_failed_confidence_call_keeps_every_pick_not_run(self):
        filing = tree()
        before = results(filing)
        after = review_filing(filing, before, client=failing_client, llm=no_llm)
        for key, result in before.items():
            self.assertEqual(after[key].value, result.value)
            self.assertEqual(after[key].status, result.status)
        self.assertFalse(after[REVENUE].review.ran)
        self.assertEqual(after[REVENUE].review.flag, NOT_RUN)

    def test_gaps_and_not_reported_fields_pass_through_without_a_review(self):
        filing = tree()
        before = results(filing)
        after = review_filing(filing, before, client=confident_except(set()), llm=no_llm)
        untouched = [key for key, r in before.items() if r.status is not Status.PICKED]
        self.assertTrue(untouched)
        for key in untouched:
            self.assertEqual(after[key], before[key])
            self.assertIsNone(after[key].review)


class ExtractTaggedLayersTests(unittest.TestCase):
    def extract(self, **kwargs):
        with patch.object(tagged, "load_tree", side_effect=lambda ticker, year: tree() if year == 2031 else None):
            return tagged.extract_tagged("EXCO", 2031, **kwargs)

    def test_layers_four_is_part_d_and_records_no_review(self):
        plain, four = self.extract(), self.extract(layers=4)
        self.assertEqual(plain.annual, four.annual)
        self.assertEqual(plain.field_provenance, four.field_provenance)
        self.assertNotIn("confidence", four.field_provenance["FY2031.revenue"])

    def test_layers_six_records_confidence_flag_decision_and_ran(self):
        result = self.extract(layers=6, client=confident_except({REVENUE}), llm=llm_choosing({REVENUE: "gap"}))
        entry = result.field_provenance["FY2031.revenue"]
        self.assertEqual(entry["status"], "gap: low confidence")
        self.assertAlmostEqual(entry["confidence"], 0.2)
        self.assertEqual(entry["flag"], "below cut-off")
        self.assertEqual(entry["decision"], "gap")
        self.assertTrue(entry["confidence_ran"])
        self.assertNotIn("revenue", result.annual.get(2031, {}))

    def test_unknown_layers_are_refused(self):
        with self.assertRaises(ValueError):
            self.extract(layers=5)


class OlderFilingFillTests(unittest.TestCase):
    def test_an_older_filing_may_fill_a_low_confidence_gap(self):
        self.assertTrue(_fillable({"status": Status.GAP_LOW_CONFIDENCE.value}))
        self.assertFalse(_fillable({"status": Status.GAP_MATHS_BROKE.value}))


if __name__ == "__main__":
    unittest.main()
