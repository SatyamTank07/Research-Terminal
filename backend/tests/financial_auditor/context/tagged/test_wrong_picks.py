"""Structures where a role used to pick a wrong value and call it confirmed: each must now give the right value or a
visible gap, never a wrong pick."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.maths import CheckResult
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_period
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

IS, BS, CF = "income_statement", "balance_sheet", "cash_flow"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"


def resolved(tree, name):
    return resolve_period(tree, PERIOD_END, backup_candidates)[name]


def value(result):
    return None if result.value is None else result.value / M


class RevenueTests(unittest.TestCase):
    def test_company_made_revenue_parts_printed_before_their_total_give_the_total(self):
        tree = make_tree({IS: [("exco:ProductSales", 600), ("exco:ServiceRevenue", 400), ("exco:TotalRevenues", 1000),
                               ("CostsAndExpenses", 700), ("OperatingIncomeLoss", 300)]},
                         calcs=[("exco:TotalRevenues", "exco:ProductSales", 1.0),
                                ("exco:TotalRevenues", "exco:ServiceRevenue", 1.0),
                                ("OperatingIncomeLoss", "exco:TotalRevenues", 1.0),
                                ("OperatingIncomeLoss", "CostsAndExpenses", -1.0)])
        self.assertEqual(value(resolved(tree, "revenue")), 1000.0)

    def test_several_company_made_revenue_lines_with_no_total_are_a_gap(self):
        tree = make_tree({IS: [("exco:ProductSales", 600), ("exco:ServiceRevenue", 400),
                               ("CostsAndExpenses", 700), ("OperatingIncomeLoss", 300)]})
        result = resolved(tree, "revenue")
        self.assertIsNone(result.value)
        self.assertEqual(result.status, Status.GAP_AMBIGUOUS)

    def test_a_marketing_expense_line_is_not_revenue(self):
        tree = make_tree({IS: [("exco:SalesAndMarketingExpense", 200), ("exco:NetSales", 1000),
                               ("OperatingIncomeLoss", 300)]})
        self.assertEqual(value(resolved(tree, "revenue")), 1000.0)


class OperatingIncomeTests(unittest.TestCase):
    def test_an_other_operating_income_line_is_not_operating_income(self):
        tree = make_tree({IS: [("Revenues", 1000), ("exco:OtherOperatingIncomeNet", 25), ("CostsAndExpenses", 800),
                               (PRETAX, 225), ("IncomeTaxExpenseBenefit", 45), ("NetIncomeLoss", 180)]},
                         calcs=[(PRETAX, "Revenues", 1.0), (PRETAX, "exco:OtherOperatingIncomeNet", 1.0),
                                (PRETAX, "CostsAndExpenses", -1.0),
                                ("NetIncomeLoss", PRETAX, 1.0), ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)])
        result = resolved(tree, "operating_income")  # the 25 line is never read as operating income; with no
        self.assertEqual((value(result), result.source), (225.0, "derived"))  # operating line, pre-tax gives it

    def test_a_company_made_operating_income_subtotal_is_read(self):
        tree = make_tree({IS: [("Revenues", 1000), ("CostsAndExpenses", 800), ("exco:OperatingIncome", 200)]},
                         calcs=[("exco:OperatingIncome", "Revenues", 1.0),
                                ("exco:OperatingIncome", "CostsAndExpenses", -1.0)])
        self.assertEqual(value(resolved(tree, "operating_income")), 200.0)


class PretaxTests(unittest.TestCase):
    def test_other_income_beside_operating_income_in_the_tax_calculation_is_not_pretax(self):
        tree = make_tree({IS: [("Revenues", 1000), ("OperatingIncomeLoss", 300), ("OtherNonoperatingIncomeExpense", 15),
                               ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 245)]},
                         calcs=[("NetIncomeLoss", "OperatingIncomeLoss", 1.0),
                                ("NetIncomeLoss", "OtherNonoperatingIncomeExpense", 1.0),
                                ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)])
        self.assertIsNone(resolved(tree, "pretax_income").value)

    def test_equity_income_printed_just_above_tax_is_not_pretax(self):
        tree = make_tree({IS: [("Revenues", 1000), (PRETAX, 280), ("IncomeLossFromEquityMethodInvestments", 20),
                               ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 230)]})
        self.assertNotEqual(value(resolved(tree, "pretax_income")), 20.0)

    def test_the_only_line_tax_is_subtracted_from_is_pretax_whatever_its_tag(self):
        tree = make_tree({IS: [("Revenues", 1000), ("exco:EarningsBeforeTaxes", 300),
                               ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 230)]},
                         calcs=[("NetIncomeLoss", "exco:EarningsBeforeTaxes", 1.0),
                                ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)])
        self.assertEqual(value(resolved(tree, "pretax_income")), 300.0)


class DebtTests(unittest.TestCase):
    def test_a_current_debt_line_on_a_balance_sheet_without_calculation_links_stays_current(self):
        tree = make_tree({BS: [("AssetsCurrent", 500), ("Assets", 2000), ("LongTermDebtCurrent", 100),
                               ("LiabilitiesCurrent", 400), ("LongTermDebtNoncurrent", 900), ("Liabilities", 1500),
                               ("StockholdersEquity", 500), ("LiabilitiesAndStockholdersEquity", 2000)]})
        self.assertEqual((value(resolved(tree, "short_term_debt")), value(resolved(tree, "long_term_debt"))),
                         (100.0, 900.0))


class CashRollTests(unittest.TestCase):
    def test_a_cash_roll_that_does_not_add_up_gaps_operating_cash_flow(self):
        tree = make_tree({CF: [("NetCashProvidedByUsedInOperatingActivities", 500),
                               ("PaymentsToAcquirePropertyPlantAndEquipment", 100),
                               ("NetCashProvidedByUsedInInvestingActivities", -100),
                               ("NetCashProvidedByUsedInFinancingActivities", -300),
                               ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecrease"
                                "IncludingExchangeRateEffect", 900)]})
        result = resolved(tree, "operating_cash_flow")
        self.assertEqual(result.status, Status.GAP_MATHS_BROKE)
        self.assertIn("cash_roll", result.reason)

    def test_a_cash_roll_that_adds_up_confirms_operating_cash_flow(self):
        tree = make_tree({CF: [("NetCashProvidedByUsedInOperatingActivities", 500),
                               ("PaymentsToAcquirePropertyPlantAndEquipment", 100),
                               ("NetCashProvidedByUsedInInvestingActivities", -100),
                               ("NetCashProvidedByUsedInFinancingActivities", -300),
                               ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecrease"
                                "IncludingExchangeRateEffect", 100)]})
        result = resolved(tree, "operating_cash_flow")
        self.assertEqual(result.status, Status.PICKED)
        self.assertIn(("cash_roll", CheckResult.HELD), [(c.name, c.result) for c in result.checks])

    def test_an_exchange_rate_line_tagged_with_any_variant_is_in_the_cash_roll(self):
        for fx in ("EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
                   "IncludingDisposalGroupAndDiscontinuedOperations", "exco:EffectOfExchangeRateChangesOnCash"):
            with self.subTest(fx=fx):
                tree = make_tree({CF: [("NetCashProvidedByUsedInOperatingActivities", 500),
                                       ("NetCashProvidedByUsedInInvestingActivities", -100),
                                       ("NetCashProvidedByUsedInFinancingActivities", -300), (fx, 40),
                                       ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncrease"
                                        "DecreaseIncludingExchangeRateEffect", 140)]})
                self.assertEqual(resolved(tree, "operating_cash_flow").status, Status.PICKED)


if __name__ == "__main__":
    unittest.main()
