"""The calibration question set: right examples from tagged picks that match the key, wrong ones from the resolver's
rejected candidates, the names extractor's real mistakes and the printed rows near our line."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from evals.extraction.calibration_set import examples_for
from tests.financial_auditor.context.tagged.trees import PERIOD_END, make_tree

IS = "income_statement"


def revenue_tree():
    return make_tree({IS: [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600),
                           ("GrossProfit", 400)]})


def examples(tree, key, names=None):
    results = resolve_filing(tree, (PERIOD_END,))
    return examples_for("EXCO", 2031, tree, PERIOD_END, results, key, names or {})


def chosen(example):
    return next(o for o in example.options.options if o.id == example.options.ours_id)


class CalibrationSetTests(unittest.TestCase):
    def test_a_pick_matching_the_key_is_a_right_example(self):
        found, skipped = examples(revenue_tree(), {"revenue": 1000.0})
        picks = [e for e in found if e.kind == "pick"]
        self.assertEqual(len(picks), 1)
        self.assertTrue(picks[0].right)
        self.assertEqual(chosen(picks[0]).value, 1000e6)

    def test_a_rejected_candidate_off_the_key_is_a_wrong_example_with_the_key_value_still_an_option(self):
        found, _ = examples(revenue_tree(), {"revenue": 1000.0})
        wrong = [e for e in found if e.kind == "rejected"]
        self.assertEqual(len(wrong), 1)
        self.assertFalse(wrong[0].right)
        self.assertEqual(chosen(wrong[0]).value, 990e6)
        self.assertIn(1000e6, [o.value for o in wrong[0].options.options])

    def test_a_neighbouring_row_off_the_key_is_a_neighbour_wrong_example(self):
        found, _ = examples(make_tree({IS: [("Revenues", 1000), ("CostOfRevenue", 600)]}), {"revenue": 1000.0})
        self.assertEqual([e.kind for e in found], ["pick", "neighbour"])
        self.assertFalse(found[1].right)
        self.assertEqual(chosen(found[1]).value, 600e6)
        self.assertIn(1000e6, [o.value for o in found[1].options.options])

    def test_a_row_already_a_real_mistake_is_not_counted_again_as_a_neighbour(self):
        found, _ = examples(revenue_tree(), {"revenue": 1000.0}, {"revenue": (600.0, "Cost of sales")})
        kinds = sorted(e.kind for e in found if not e.right)
        self.assertEqual(kinds, ["names", "rejected"])  # the 600 row is the names mistake, not also a neighbour

    def test_a_names_mistake_is_a_wrong_example_labelled_with_its_row(self):
        tree = make_tree({IS: [("Revenues", 1000), ("CostOfRevenue", 600)]})
        found, _ = examples(tree, {"revenue": 1000.0}, {"revenue": (950.0, "Net sales")})
        wrong = [e for e in found if e.kind == "names"]
        self.assertEqual(len(wrong), 1)
        self.assertEqual(chosen(wrong[0]).labels, ("Net sales",))
        self.assertEqual(chosen(wrong[0]).value, 950e6)
        self.assertTrue(wrong[0].options.options[-1].is_none)

    def test_a_names_mistake_equal_to_an_existing_option_reuses_it(self):
        found, _ = examples(revenue_tree(), {"revenue": 1000.0}, {"revenue": (990.0, "Sales, net")})
        wrong = [e for e in found if e.kind in ("rejected", "names")]
        self.assertEqual(len(wrong), 1)  # the rejected 990 and the names 990 are one wrong example

    def test_a_names_mistake_with_no_row_label_is_skipped_and_counted(self):
        tree = make_tree({IS: [("Revenues", 1000)]})
        found, skipped = examples(tree, {"revenue": 1000.0}, {"revenue": (950.0, "")})
        self.assertEqual([e.kind for e in found], ["pick"])
        self.assertEqual(skipped["names without a row label"], 1)

    def test_a_right_names_value_is_no_example(self):
        tree = make_tree({IS: [("Revenues", 1000)]})
        found, _ = examples(tree, {"revenue": 1000.0}, {"revenue": (1000.2, "Revenues")})
        self.assertEqual([e.kind for e in found], ["pick"])

    def test_a_field_whose_pick_misses_the_key_gives_no_example(self):
        found, skipped = examples(revenue_tree(), {"revenue": 1100.0}, {"revenue": (990.0, "Sales")})
        self.assertEqual(found, [])
        self.assertEqual(skipped["pick not right"], 1)

    def test_a_wrong_example_never_has_the_key_value_as_ours(self):
        found, _ = examples(revenue_tree(), {"revenue": 1000.0}, {"revenue": (950.0, "Net sales")})
        for e in found:
            if not e.right:
                self.assertNotAlmostEqual(chosen(e).value, 1000e6)

    def test_options_keep_statement_order_so_the_question_matches_production(self):
        found, _ = examples(revenue_tree(), {"revenue": 1000.0})
        right, wrong = (next(e for e in found if e.kind == k) for k in ("pick", "rejected"))
        self.assertEqual(right.options.options, wrong.options.options)
        self.assertNotEqual(right.options.ours_id, wrong.options.ours_id)


if __name__ == "__main__":
    unittest.main()
