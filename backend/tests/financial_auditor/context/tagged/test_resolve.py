"""The resolver: each field's candidates, the maths, and a value or a reasoned gap."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.maths import CheckResult
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.services.statement_tree import TreeFact
from tests.financial_auditor.context.tagged.trees import PERIOD_END, M, make_tree

IS = "income_statement"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
TAX_CALC = [("NetIncomeLoss", PRETAX, 1.0), ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)]


def income(rows, calcs=TAX_CALC, **kw):
    return make_tree({IS: rows}, calcs=calcs, **kw)


def result(tree, field):
    return resolve_filing(tree, (PERIOD_END,))[(field, PERIOD_END)]


class PickTests(unittest.TestCase):
    def test_one_candidate_with_its_checks_held_is_picked(self):
        tree = income([(PRETAX, 280), ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 210)])
        r = result(tree, "pretax_income")
        self.assertEqual((r.status, r.value), (Status.PICKED, 280 * M))
        self.assertTrue(any(c.result is CheckResult.HELD for c in r.checks))

    def test_one_candidate_with_nothing_checkable_is_picked_and_says_so(self):
        tree = income([("Revenues", 1000)], calcs=())
        r = result(tree, "revenue")
        self.assertEqual(r.status, Status.PICKED)
        self.assertFalse(any(c.result is CheckResult.HELD for c in r.checks))
        self.assertIn("unchecked", r.reason)

    def test_two_equal_candidates_are_one_value(self):
        tree = make_tree({IS: [("Revenues", 1000)]},
                         notes={"InterestNote": [("InterestExpense", 45)], "DebtNote": [("InterestExpenseDebt", 45)]})
        self.assertEqual(result(tree, "interest_expense").status, Status.PICKED)


class GapTests(unittest.TestCase):
    def test_two_different_candidates_the_maths_cannot_choose_are_ambiguous(self):
        tree = income([("InterestExpense", 20), ("InterestExpenseNonoperating", 25)], calcs=())
        r = result(tree, "interest_expense")
        self.assertEqual((r.status, r.value), (Status.GAP_AMBIGUOUS, None))
        self.assertEqual(sorted(c.value / M for c in r.rejected), [20, 25])

    def test_the_maths_chooses_between_two_candidates_when_only_one_holds(self):
        rows = [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600), ("GrossProfit", 400)]
        tree = income(rows, calcs=())
        r = result(tree, "revenue")
        self.assertEqual((r.status, r.value), (Status.PICKED, 1000 * M))
        self.assertIn("maths", r.reason)

    def test_a_broken_identity_with_no_alternative_gaps_every_field_in_it(self):
        tree = income([("Revenues", 1000), ("CostOfRevenue", 600), ("GrossProfit", 420)], calcs=())
        for field in ("revenue", "cost_of_revenue", "gross_profit"):
            r = result(tree, field)
            self.assertEqual((r.status, r.value), (Status.GAP_MATHS_BROKE, None), field)

    def test_a_broken_calculation_link_gaps_the_fields_on_it(self):
        tree = income([(PRETAX, 280), ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 200)])
        self.assertEqual(result(tree, "pretax_income").status, Status.GAP_MATHS_BROKE)
        self.assertEqual(result(tree, "income_tax_expense").status, Status.GAP_MATHS_BROKE)

    def test_a_line_tagged_twice_with_different_values_is_ambiguous(self):
        clash = TreeFact("us-gaap:Revenues", 1040 * M, "2031-01-01", PERIOD_END, {}, "iso4217:USD", -6, False, "",
                         None, "", "")
        tree = income([("Revenues", 1000)], calcs=(), extra_facts=[clash])
        self.assertEqual(result(tree, "revenue").status, Status.GAP_AMBIGUOUS)

    def test_an_optional_line_missing_from_a_present_statement_is_not_reported(self):
        tree = income([("Revenues", 1000)], calcs=())
        self.assertEqual(result(tree, "operating_income").status, Status.NOT_REPORTED)

    def test_a_required_line_missing_from_a_present_statement_is_a_no_tag_gap(self):
        tree = income([("CostOfRevenue", 600)], calcs=())
        self.assertEqual(result(tree, "revenue").status, Status.GAP_NO_TAG)

    def test_a_missing_statement_gaps_its_fields_and_leaves_the_others(self):
        tree = make_tree({"balance_sheet": [("Assets", 10)]})
        results = resolve_filing(tree, (PERIOD_END,))
        self.assertEqual(results[("revenue", PERIOD_END)].status, Status.GAP_NO_TAG)
        self.assertIn("income statement", results[("revenue", PERIOD_END)].reason)


if __name__ == "__main__":
    unittest.main()
