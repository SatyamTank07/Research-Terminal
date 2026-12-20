"""The calibration report: the cut-off that flags 90% of wrong examples, what it costs in right ones, the bins, and a
model whose call fails reported as failed."""

import json
import unittest

from app.agents.specialized.financial_auditor.context.tagged.confidence import question_id
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.services.ai_gateway import ChoiceAnswer, DecisionError
from evals.extraction.calibration import (
    Scored, auroc, bins, cached_llm, cutoff_for, decide_examples, flagged_share, score_model,
)
from evals.extraction.calibration_set import examples_for
from tests.financial_auditor.context.tagged.trees import PERIOD_END, make_tree

IS = "income_statement"


def wrong(p, always=False, kind="neighbour"):
    return Scored(False, kind, p, always)


def right(p, always=False):
    return Scored(True, "pick", p, always)


class CutoffTests(unittest.TestCase):
    def test_lowest_cutoff_that_flags_ninety_percent_of_wrong_examples(self):
        scored = [wrong(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)] + [right(0.99), right(0.85)]
        cutoff = cutoff_for(scored)
        self.assertGreater(cutoff, 0.9)
        self.assertLessEqual(cutoff, 0.95)
        self.assertAlmostEqual(flagged_share(scored, cutoff, right=False), 0.9)
        self.assertAlmostEqual(flagged_share(scored, cutoff, right=True), 0.5)  # 0.85 flagged, 0.99 not

    def test_examples_flagged_anyway_count_without_raising_the_cutoff(self):
        scored = [wrong(0.99, always=True)] * 9 + [wrong(0.97)]
        self.assertEqual(cutoff_for(scored), 0.0)

    def test_no_wrong_examples_means_no_cutoff(self):
        self.assertEqual(cutoff_for([right(0.9)]), 0.0)


class BinTests(unittest.TestCase):
    def test_bins_add_up_to_the_example_count(self):
        scored = [right(0.0), right(0.19), wrong(0.2), right(0.55), wrong(0.8), right(1.0), right(0.999)]
        table = bins(scored)
        self.assertEqual(len(table), 5)
        self.assertEqual(sum(row["count"] for row in table), len(scored))
        self.assertEqual(table[-1]["count"], 3)
        self.assertAlmostEqual(table[-1]["actual"], 2 / 3)

    def test_auroc_is_one_when_every_right_example_outranks_every_wrong_one(self):
        self.assertEqual(auroc([right(0.9), right(0.8), wrong(0.2), wrong(0.1)]), 1.0)
        self.assertEqual(auroc([right(0.5), wrong(0.5)]), 0.5)


class FailingClient:
    def __call__(self, model, text, questions, *, cache_dir=None):
        raise DecisionError("decision call failed: model not found")


def filing():
    tree = make_tree({IS: [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600),
                           ("GrossProfit", 400)]}, chunk_markdown={IS: "| Revenues | 1,000 |"})
    found, _ = examples_for("EXCO", 2031, tree, PERIOD_END, resolve_filing(tree, (PERIOD_END,)),
                            {"revenue": 1000.0}, {})
    return tree, found


class ScoreModelTests(unittest.TestCase):
    def test_a_model_whose_call_fails_is_reported_failed_not_scored(self):
        tree, found = filing()
        result = score_model("m", {("EXCO", 2031): tree}, found, client=FailingClient())
        self.assertTrue(result.failed)
        self.assertIn("model not found", result.error)
        self.assertEqual(result.scored, [])

    def test_each_example_reads_its_own_option_from_one_answer_per_question(self):
        tree, found = filing()
        calls = []

        def client(model, text, questions, *, cache_dir=None):
            calls.append(questions)
            return {q.id: ChoiceAnswer(q.id, {"a": 0.7, "b": 0.2, "c": 0.1}, "a") for q in questions}

        result = score_model("m", {("EXCO", 2031): tree}, found, client=client)
        self.assertFalse(result.failed)
        self.assertEqual(len(calls), 1)
        by_kind = {s.kind: s for s in result.scored}
        self.assertAlmostEqual(by_kind["pick"].probability, 0.7)
        self.assertFalse(by_kind["pick"].always_flagged)
        self.assertAlmostEqual(by_kind["rejected"].probability, 0.2)
        self.assertTrue(by_kind["rejected"].always_flagged)  # another option is on top


def choose(choice):
    def llm(model, prompt, **kwargs):
        return json.dumps({"answers": [{"id": question_id("revenue", PERIOD_END), "choice": choice, "reason": "r"}]})
    return llm


class DecisionComparisonTests(unittest.TestCase):
    def run_with(self, llm):
        tree, found = filing()
        return decide_examples("m", {("EXCO", 2031): tree}, found, found, llm=llm, cache_dir=None)

    def test_choosing_the_right_option_keeps_right_and_fixes_wrong_when_the_maths_confirms(self):
        result = self.run_with(choose("a"))  # a = Revenues 1,000 (the key)
        self.assertEqual(result.calls, 1)
        self.assertEqual(result.outcomes[("right", "kept")], 1)
        self.assertEqual(result.outcomes[("real", "fixed")], 1)  # the rejected 990
        self.assertEqual(result.outcomes[("neighbour", "fixed")], 1)  # cost of revenue 600

    def test_choosing_a_wrong_option_the_maths_breaks_loses_the_right_example_to_a_gap(self):
        result = self.run_with(choose("b"))  # b = 990: gross profit no longer adds up
        self.assertEqual(result.outcomes[("right", "gap")], 1)
        self.assertEqual(result.outcomes[("real", "still wrong")], 1)  # 990 kept: it is ours there

    def test_a_gap_answer_gaps_every_example(self):
        result = self.run_with(choose("gap"))
        self.assertEqual(result.outcomes[("right", "gap")], 1)
        self.assertEqual(result.outcomes[("real", "gap")] + result.outcomes[("neighbour", "gap")], 2)

    def test_a_model_that_fails_with_and_without_json_mode_is_reported_failed(self):
        def llm(model, prompt, **kwargs):
            raise RuntimeError("unknown model")
        result = self.run_with(llm)
        self.assertTrue(result.failed)
        self.assertIn("unknown model", result.error)

    def test_a_model_that_rejects_json_mode_is_asked_in_plain_text(self):
        modes = []

        def llm(model, prompt, **kwargs):
            modes.append(kwargs.get("json_mode", False))
            if kwargs.get("json_mode"):
                raise RuntimeError("response_format not supported")
            return "ok"
        self.assertEqual(cached_llm("m", "p", llm=llm, cache_dir=None), "ok")
        self.assertEqual(modes, [True, False])


if __name__ == "__main__":
    unittest.main()
