"""The confidence step: one decision call per filing, our pick's probability read by option id, flags, and every
failure kept as "confidence not run" (never a gap)."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.confidence import (
    NO_ANSWER, NOT_RUN, OTHER_ON_TOP, BELOW_CUTOFF, questions_for, score_filing, shared_text,
)
from app.agents.specialized.financial_auditor.context.tagged.definitions import FIELD_DEFINITIONS
from app.agents.specialized.financial_auditor.context.tagged.options import build_options
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.services.ai_gateway import ChoiceAnswer, DecisionError
from tests.financial_auditor.context.tagged.trees import PERIOD_END, make_tree

IS, BS, CF = "income_statement", "balance_sheet", "cash_flow"
MARKDOWN = {IS: "| Income statement | 2031 |\n| Revenues | 1,000 |", BS: "| Balance sheet | 2031 |",
            CF: "| Cash flows | 2031 |"}


def tree():
    return make_tree({IS: [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600),
                          ("GrossProfit", 400)],
                      BS: [("Assets", 5000)], CF: [("NetCashProvidedByUsedInOperatingActivities", 300)]},
                     chunk_markdown=MARKDOWN)


def options(filing):
    built = build_options(filing, resolve_filing(filing, (PERIOD_END,)))
    return {key: value for key, value in built.items() if key[0] == "revenue"}


class FakeClient:
    def __init__(self, answers=None, error=None):
        self.answers, self.error, self.calls = answers, error, []

    def __call__(self, model, text, questions, *, cache_dir=None):
        self.calls.append((model, text, list(questions)))
        if self.error:
            raise self.error
        return self.answers(questions) if callable(self.answers) else (self.answers or {})


def answer_with(probabilities, top):
    return lambda questions: {q.id: ChoiceAnswer(q.id, probabilities, top) for q in questions}


def score(client, filing=None, cutoff=0.8, **kwargs):
    filing = filing or tree()
    return score_filing(filing, options(filing), client=client, model="m", cutoff=cutoff, **kwargs)


class SharedTextTests(unittest.TestCase):
    def test_each_statement_once_and_the_definitions_asked(self):
        text = shared_text(tree(), ["revenue"])
        for markdown in MARKDOWN.values():
            self.assertEqual(text.count(markdown), 1)
        self.assertIn(FIELD_DEFINITIONS["revenue"], text)
        self.assertNotIn(FIELD_DEFINITIONS["total_assets"], text)

    def test_no_status_reason_or_check_name_reaches_the_model(self):
        filing = tree()
        built = options(filing)
        text = shared_text(filing, ["revenue"]) + repr(questions_for(built))
        for word in ("picked", "rejected", "neighbouring row", "maths", "identity", "check", "status"):
            self.assertNotIn(word, text.lower())


class QuestionTests(unittest.TestCase):
    def test_one_question_per_option_set_with_every_option_id(self):
        built = options(tree())
        questions = questions_for(built)
        self.assertEqual(len(questions), len(built))
        (field_options,) = built.values()
        self.assertEqual([o for o, _ in questions[0].options], [o.id for o in field_options.options])
        self.assertIn("2031", questions[0].prompt)
        self.assertIn(FIELD_DEFINITIONS["revenue"], questions[0].prompt)


class ScoreTests(unittest.TestCase):
    def ours(self):
        (field_options,) = options(tree()).values()
        return field_options.ours_id

    def test_probability_read_by_option_id(self):
        result = score(FakeClient(answer_with({"b": 0.05, self.ours(): 0.93}, self.ours())))
        (confidence,) = result.values()
        self.assertAlmostEqual(confidence.probability, 0.93)
        self.assertFalse(confidence.flagged)
        self.assertTrue(confidence.ran)

    def test_below_the_cutoff_is_flagged(self):
        (confidence,) = score(FakeClient(answer_with({self.ours(): 0.6}, self.ours()))).values()
        self.assertTrue(confidence.flagged)
        self.assertEqual(confidence.reason, BELOW_CUTOFF)

    def test_another_option_on_top_is_flagged_even_above_the_cutoff(self):
        (confidence,) = score(FakeClient(answer_with({self.ours(): 0.85, "b": 0.9}, "b"))).values()
        self.assertTrue(confidence.flagged)
        self.assertEqual(confidence.reason, OTHER_ON_TOP)
        self.assertEqual(confidence.top, "b")

    def test_a_missing_answer_reads_as_zero_and_is_flagged(self):
        (confidence,) = score(FakeClient({})).values()
        self.assertEqual(confidence.probability, 0.0)
        self.assertTrue(confidence.flagged)
        self.assertEqual(confidence.reason, NO_ANSWER)

    def test_our_pick_missing_from_the_probabilities_reads_as_zero(self):
        (confidence,) = score(FakeClient(answer_with({"b": 0.9}, None))).values()
        self.assertEqual(confidence.probability, 0.0)
        self.assertEqual(confidence.top, "b")
        self.assertTrue(confidence.flagged)

    def test_a_failed_call_keeps_every_pick_unflagged_and_not_run(self):
        (confidence,) = score(FakeClient(error=DecisionError("boom"))).values()
        self.assertFalse(confidence.ran)
        self.assertFalse(confidence.flagged)
        self.assertEqual(confidence.reason, NOT_RUN)

    def test_text_over_the_window_makes_no_call(self):
        client = FakeClient(answer_with({}, None))
        (confidence,) = score(client, max_chars=50).values()
        self.assertEqual(client.calls, [])
        self.assertFalse(confidence.ran)
        self.assertFalse(confidence.flagged)

    def test_no_printed_statement_makes_no_call(self):
        filing = make_tree({IS: [("Revenues", 1000), ("CostOfRevenue", 600)]})
        client = FakeClient(answer_with({}, None))
        (confidence,) = score(client, filing=filing).values()
        self.assertEqual(client.calls, [])
        self.assertFalse(confidence.ran)

    def test_nothing_to_ask_makes_no_call(self):
        client = FakeClient()
        self.assertEqual(score_filing(tree(), {}, client=client, model="m", cutoff=0.8), {})
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
