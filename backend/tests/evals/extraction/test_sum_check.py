"""The reviewer test on calculated values: which wrong builds are made, how they are asked, how answers are counted."""

import json
import unittest

from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from evals.extraction.sum_check import (
    EXTRA, FLIPPED, KEPT_IN, MISSING, RIGHT, UNSEEN, SumExample, ask, examples_for, rounds,
)
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

LEASED = "LongTermDebtAndCapitalLeaseObligationsCurrent"


def debt_tree(lease=("LeaseNote", "note")):
    """Short-term debt 20 + 60 less 10 of leases = 70, long-term 800; the lease printed in a note, or on the sheet."""
    role, chunk = lease
    current = {"parent": "LiabilitiesCurrentAbstract"}
    rows = [("LiabilitiesCurrentAbstract", None), ("AccountsPayableCurrent", 150, current),
            ("ShortTermBorrowings", 20, current), (LEASED, 60, current), ("LiabilitiesCurrent", 230, current),
            ("LongTermDebtNoncurrent", 800), ("Liabilities", 1030)]
    notes = {role: [("FinanceLeaseLiabilityCurrent", 10, {"duration": False, "chunk_id": chunk})]}
    return make_tree({"balance_sheet": rows}, notes=notes)


def built(tree, debt_key=870.0, key=None):
    results = resolve_filing(tree, [PERIOD_END])
    return results, examples_for(tree, results, PERIOD_END, key or {}, debt_key)


def by_kind(examples):
    return {e.kind: round(e.candidate.value / M, 1) for e in examples}


class ExamplesTests(unittest.TestCase):
    def test_wrong_builds_of_a_sum_less_a_part_from_a_note(self):
        _, examples = built(debt_tree())
        self.assertEqual({e.field for e in examples}, {"short_term_debt"})  # the printed long-term line is no sum
        self.assertEqual(by_kind(examples), {RIGHT: 70, MISSING: 10, FLIPPED: 90, UNSEEN: 80, EXTRA: 220})

    def test_a_part_left_in_is_seen_when_a_statement_prints_it(self):
        _, examples = built(debt_tree(("LeaseNote", "balance_sheet")))
        self.assertEqual(by_kind(examples)[KEPT_IN], 80)

    def test_a_wrong_build_adds_up_and_names_just_its_parts(self):
        _, examples = built(debt_tree())
        for e in examples:
            self.assertTrue(e.candidate.parts, e.kind)
        missing = next(e.candidate for e in examples if e.kind == MISSING)
        self.assertNotIn(LEASED, missing.reason)

    def test_debt_that_only_nearly_gives_the_keys_total_is_not_an_example(self):
        self.assertEqual(built(debt_tree(), debt_key=873.0)[1], [])
        self.assertEqual(built(debt_tree(), debt_key=None)[1], [])

    def test_a_value_off_the_key_or_not_in_it_is_not_an_example(self):
        tree = make_tree({"balance_sheet": [
            ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", 530), ("MinorityInterest", 30)]})
        self.assertEqual(built(tree)[1], [])
        self.assertEqual(built(tree, key={"stockholders_equity": 530.0})[1], [])
        self.assertIn(RIGHT, by_kind(built(tree, key={"stockholders_equity": 500.0})[1]))


class RoundsTests(unittest.TestCase):
    def test_right_first_then_one_wrong_build_per_field_a_call(self):
        examples = [SumExample(f, PERIOD_END, k, None) for f in ("a", "b") for k in (RIGHT, MISSING, FLIPPED, EXTRA)]
        calls = rounds(examples)
        self.assertEqual([[(e.field, e.kind) for e in call] for call in calls[:2]],
                         [[("a", RIGHT), ("b", RIGHT)], [("a", MISSING), ("b", FLIPPED)]])
        self.assertEqual(sorted((e.field, e.kind) for call in calls for e in call),
                         sorted((e.field, e.kind) for e in examples))
        self.assertEqual(rounds(examples, wrong_rounds=1), calls[:2])


class AskTests(unittest.TestCase):
    def outcome(self, kind, pick):
        """The outcome when the reviewer answers with `pick(options text)` for the example's one question."""
        tree = debt_tree()
        results, examples = built(tree)
        example = next(e for e in examples if e.kind == kind)

        def llm(model, prompt):
            lines = [line for line in prompt.splitlines() if line.startswith("- [")]
            choice = pick(lines)
            return json.dumps({"answers": [{"id": f"short_term_debt__{PERIOD_END.replace('-', '_')}",
                                            "choice": choice, "reason": "because"}]})
        ((_, outcome, reason),) = ask(tree, results, [example], "model", llm)
        self.assertEqual(reason, "because")
        return outcome

    def test_kept_blanked_and_switched(self):
        amount = lambda text: lambda lines: next(l for l in lines if text in l).split("]")[0][3:]
        self.assertEqual(self.outcome(RIGHT, amount("70,000,000")), "kept")
        self.assertEqual(self.outcome(FLIPPED, amount("90,000,000")), "kept")
        self.assertEqual(self.outcome(FLIPPED, lambda lines: "gap"), "blanked")
        # a switch to another printed row that no maths check confirms is a gap in production
        self.assertEqual(self.outcome(FLIPPED, amount("150,000,000")), "blanked")


if __name__ == "__main__":
    unittest.main()
