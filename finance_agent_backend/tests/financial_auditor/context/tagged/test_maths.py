"""Maths checks: the filing's own calculation links and the accounting identities, with a rounding tolerance read from
each fact's stated precision."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.maths import (
    CheckResult,
    calculation_checks,
    evaluate,
    helper_values,
    identity_checks,
    tolerance,
)
from app.services.statement_tree import StatementChunk, build_tree
from tests.test_statement_tree import INCOME_ARCS, INCOME_CHUNK, INCOME_FACTS, PERIOD_END, calc, fact, pres

M = 1e6
Y = "2031-12-31"


def values(**pairs):
    """field -> (value, decimals) in millions precision."""
    return {name: (value, -6) for name, value in pairs.items()}


class ToleranceTests(unittest.TestCase):
    def test_three_terms_in_millions_allow_one_and_a_half_million(self):
        self.assertEqual(tolerance([-6, -6, -6]), 1.5e6)

    def test_an_exact_term_adds_nothing(self):
        self.assertEqual(tolerance([-6, None]), 0.5e6)


class EvaluateTests(unittest.TestCase):
    def test_a_total_equal_to_its_weighted_terms_holds(self):
        check = evaluate("op", Y, ("total", 300 * M, -6), [(1.0, "a", 1000 * M, -6), (-1.0, "b", 700.4 * M, -6)])
        self.assertIs(check.result, CheckResult.HELD)

    def test_a_total_off_by_more_than_the_rounding_is_broken_with_the_signed_difference(self):
        check = evaluate("op", Y, ("total", 310 * M, -6), [(1.0, "a", 1000 * M, -6), (-1.0, "b", 700 * M, -6)])
        self.assertIs(check.result, CheckResult.BROKEN)
        self.assertEqual(check.difference, 10 * M)

    def test_a_missing_term_is_not_checkable_never_broken(self):
        check = evaluate("op", Y, ("total", 310 * M, -6), [(1.0, "a", 1000 * M, -6), (-1.0, "b", None, None)])
        self.assertIs(check.result, CheckResult.NOT_CHECKABLE)


class CalculationCheckTests(unittest.TestCase):
    def setUp(self):
        self.tree = build_tree(INCOME_FACTS, INCOME_ARCS, [INCOME_CHUNK], PERIOD_END)
        self.role = self.tree.statement_role("income_statement")

    def test_each_calculation_parent_with_a_value_is_checked(self):
        (check,) = calculation_checks(self.tree, self.role, Y)
        self.assertEqual(check.name, "us-gaap:OperatingIncomeLoss")
        self.assertIs(check.result, CheckResult.HELD)

    def test_a_child_off_breaks_its_parent(self):
        facts = [f for f in INCOME_FACTS if f.concept != "us-gaap:CostOfRevenue"] + [fact("CostOfRevenue", 650 * M)]
        tree = build_tree(facts, INCOME_ARCS, [INCOME_CHUNK], PERIOD_END)
        (check,) = calculation_checks(tree, tree.statement_role("income_statement"), Y)
        self.assertIs(check.result, CheckResult.BROKEN)

    def test_a_role_without_calculation_links_gives_no_checks(self):
        arcs = [a for a in INCOME_ARCS if a.kind == "presentation"]
        tree = build_tree(INCOME_FACTS, arcs, [INCOME_CHUNK], PERIOD_END)
        self.assertEqual(calculation_checks(tree, tree.statement_role("income_statement"), Y), [])

    def test_a_parent_without_a_value_for_the_period_is_skipped(self):
        self.assertEqual(calculation_checks(self.tree, self.role, "2029-12-31"), [])


class IdentityTests(unittest.TestCase):
    def check(self, name, numbers):
        return next(c for c in identity_checks(numbers, Y) if c.name == name)

    def test_gross_profit_is_revenue_less_cost(self):
        ok = values(gross_profit=400 * M, revenue=1000 * M, cost_of_revenue=600 * M)
        self.assertIs(self.check("gross_profit", ok).result, CheckResult.HELD)
        off = values(gross_profit=420 * M, revenue=1000 * M, cost_of_revenue=600 * M)
        self.assertIs(self.check("gross_profit", off).result, CheckResult.BROKEN)

    def test_assets_equal_liabilities_and_equity(self):
        ok = values(total_assets=500 * M, liabilities_and_equity=500 * M)
        self.assertIs(self.check("balance", ok).result, CheckResult.HELD)
        off = values(total_assets=500 * M, liabilities_and_equity=520 * M)
        self.assertIs(self.check("balance", off).result, CheckResult.BROKEN)

    def test_assets_equal_liabilities_mezzanine_and_equity_with_minority_interests(self):
        ok = values(total_assets=500 * M, liabilities=300 * M, temporary_equity=20 * M, equity_including_minority=180 * M)
        self.assertIs(self.check("balance_parts", ok).result, CheckResult.HELD)
        off = values(total_assets=500 * M, liabilities=300 * M, temporary_equity=20 * M, equity_including_minority=150 * M)
        self.assertIs(self.check("balance_parts", off).result, CheckResult.BROKEN)

    def test_attributable_net_income_is_the_total_less_the_minority_share(self):
        ok = values(net_income=90 * M, net_income_total=100 * M, minority_income=10 * M)
        self.assertIs(self.check("attributable", ok).result, CheckResult.HELD)
        off = values(net_income=100 * M, net_income_total=100 * M, minority_income=10 * M)
        self.assertIs(self.check("attributable", off).result, CheckResult.BROKEN)

    def test_the_cash_roll_adds_the_three_sections_and_fx(self):
        ok = values(cash_change=15 * M, operating_total=100 * M, investing=-60 * M, financing=-30 * M, fx=5 * M)
        self.assertIs(self.check("cash_roll", ok).result, CheckResult.HELD)
        off = values(cash_change=15 * M, operating_total=100 * M, investing=-60 * M, financing=-20 * M, fx=5 * M)
        self.assertIs(self.check("cash_roll", off).result, CheckResult.BROKEN)

    def test_pretax_less_tax_missing_net_income_is_not_checkable_since_other_lines_may_sit_below_tax(self):
        held = values(net_income_total=75 * M, pretax_income=100 * M, income_tax_expense=25 * M)
        self.assertIs(self.check("pretax_tax", held).result, CheckResult.HELD)
        miss = values(net_income_total=80 * M, pretax_income=100 * M, income_tax_expense=25 * M)
        self.assertIs(self.check("pretax_tax", miss).result, CheckResult.NOT_CHECKABLE)

    def test_period_end_shares_sit_within_a_band_of_diluted_shares(self):
        ok = values(period_end_shares_outstanding=950 * M, weighted_diluted_shares=1000 * M)
        self.assertIs(self.check("shares_band", ok).result, CheckResult.HELD)
        off = values(period_end_shares_outstanding=95 * M, weighted_diluted_shares=1000 * M)
        self.assertIs(self.check("shares_band", off).result, CheckResult.BROKEN)

    def test_an_identity_missing_a_term_is_not_checkable(self):
        self.assertIs(self.check("gross_profit", values(revenue=1000 * M)).result, CheckResult.NOT_CHECKABLE)


class HelperValueTests(unittest.TestCase):
    def test_helpers_come_from_the_statement_roles(self):
        bs_role = "http://exco.com/role/BalanceSheet"
        arcs = [pres(bs_role, "BalanceSheetAbstract", "Assets", 1),
                pres(bs_role, "BalanceSheetAbstract", "LiabilitiesAndStockholdersEquity", 2)]
        facts = [fact("Assets", 500 * M, PERIOD_END, chunk_id="bs"),
                 fact("LiabilitiesAndStockholdersEquity", 500 * M, PERIOD_END, chunk_id="bs")]
        tree = build_tree(facts, arcs, [StatementChunk("bs", "balance_sheet", "", 5)], PERIOD_END)
        self.assertEqual(helper_values(tree, Y)["liabilities_and_equity"], (500 * M, -6))
        self.assertNotIn("liabilities", helper_values(tree, Y))

    def test_lines_that_exist_only_when_non_zero_read_zero_when_their_statement_lacks_them(self):
        tree = build_tree(INCOME_FACTS, INCOME_ARCS, [INCOME_CHUNK], PERIOD_END)
        helpers = helper_values(tree, Y)
        self.assertEqual(helpers["minority_income"], (0.0, None))
        self.assertNotIn("fx", helpers)  # no cash flow statement: unknown, not zero

    def test_minority_income_is_unknown_not_zero_when_a_statement_prints_a_different_total(self):
        from tests.financial_auditor.context.tagged.trees import make_tree
        tree = make_tree({"income_statement": [("NetIncomeLoss", 90)], "cash_flow": [("ProfitLoss", 93)]})
        self.assertNotIn("minority_income", helper_values(tree, Y))
        tree = make_tree({"income_statement": [("NetIncomeLoss", 90)]}, notes={"EquityStatement": [("ProfitLoss", 93)]})
        self.assertNotIn("minority_income", helper_values(tree, Y))


if __name__ == "__main__":
    unittest.main()
