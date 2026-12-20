"""Operating income for a statement that prints none: pre-tax income less the non-operating lines the filing's own
calculation links put inside it, each signed by the links that lead to it."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates, is_nonoperating
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
FINANCE_ARM = {("us-gaap:ProductOrServiceAxis", "us-gaap:FinancialServiceMember"): 100.0}


def income_tree(costs=(("CostOfRevenue", 650.0), ("InterestExpense", 50.0), ("SellingGeneralAndAdministrativeExpense", 100.0)),
                revenue_parts=(), printed_costs=800.0, revenue_members=None, extra=()):
    """Revenue 1,000 less costs 800 plus 30 of non-operating income = 230 pre-tax; tax 50; net income 180."""
    rows = [("Revenues", 1000.0, {"members": revenue_members or {}})]
    rows += [(name, value, {"parent": "Revenues"}) for name, value in revenue_parts]
    rows += [("CostsAndExpenses", printed_costs)] + [(name, value, {"parent": "CostsAndExpenses"}) for name, value in costs]
    rows += [("NonoperatingIncomeExpense", 30.0), *extra, (PRETAX, 230.0), ("IncomeTaxExpenseBenefit", 50.0),
             ("NetIncomeLoss", 180.0)]
    calcs = [(PRETAX, "Revenues", 1.0), (PRETAX, "CostsAndExpenses", -1.0), (PRETAX, "NonoperatingIncomeExpense", 1.0),
             ("NetIncomeLoss", PRETAX, 1.0), ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)]
    calcs += [("Revenues", name, 1.0) for name, _ in revenue_parts]
    calcs += [("CostsAndExpenses", name, 1.0) for name, _ in costs]
    return make_tree({"income_statement": rows}, calcs)


def _rows():
    """The cost, non-operating, pre-tax, tax and net income rows of `income_tree`, after its revenue line."""
    return [("CostsAndExpenses", 800.0), ("CostOfRevenue", 650.0, {"parent": "CostsAndExpenses"}),
            ("InterestExpense", 50.0, {"parent": "CostsAndExpenses"}),
            ("SellingGeneralAndAdministrativeExpense", 100.0, {"parent": "CostsAndExpenses"}),
            ("NonoperatingIncomeExpense", 30.0), (PRETAX, 230.0), ("IncomeTaxExpenseBenefit", 50.0),
            ("NetIncomeLoss", 180.0)]


def _calcs():
    return [(PRETAX, "Revenues", 1.0), (PRETAX, "CostsAndExpenses", -1.0), (PRETAX, "NonoperatingIncomeExpense", 1.0),
            ("NetIncomeLoss", PRETAX, 1.0), ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0),
            ("CostsAndExpenses", "CostOfRevenue", 1.0), ("CostsAndExpenses", "InterestExpense", 1.0),
            ("CostsAndExpenses", "SellingGeneralAndAdministrativeExpense", 1.0)]


def operating_income(tree):
    return resolve_filing(tree, [PERIOD_END], backup_candidates)[("operating_income", PERIOD_END)]


class DerivationTests(unittest.TestCase):
    def test_non_operating_lines_are_taken_out_of_pre_tax_income_with_their_signs(self):
        result = operating_income(income_tree())
        self.assertIs(result.status, Status.PICKED)
        self.assertEqual(result.source, "derived")
        self.assertAlmostEqual(result.value / M, 250.0)  # 230 + 50 interest - 30 non-operating income
        self.assertIn("removed: InterestExpense, NonoperatingIncomeExpense", result.chosen.reason)

    def test_a_company_tag_named_as_non_operating_is_taken_out(self):
        tree = income_tree(revenue_parts=(("exco:EquityMethodIncomeFromAffiliates", 40.0), ("Revenue", 960.0)))
        self.assertAlmostEqual(operating_income(tree).value / M, 210.0)  # the affiliates' 40 is not operating

    def test_a_company_tag_without_non_operating_words_stays_operating(self):
        tree = income_tree(costs=(("exco:ProductionExpenses", 650.0), ("InterestExpense", 50.0),
                                  ("SellingGeneralAndAdministrativeExpense", 100.0)))
        self.assertAlmostEqual(operating_income(tree).value / M, 250.0)

    def test_with_a_finance_arm_interest_expense_stays_operating(self):
        self.assertAlmostEqual(operating_income(income_tree(revenue_members=FINANCE_ARM)).value / M, 200.0)

    def test_a_subtotal_that_does_not_add_up_gives_no_value(self):
        self.assertIsNone(operating_income(income_tree(printed_costs=900.0)).value)

    def test_a_non_operating_line_without_a_value_gives_no_value(self):
        tree = income_tree(costs=(("CostOfRevenue", 650.0), ("InterestExpense", None),
                                  ("SellingGeneralAndAdministrativeExpense", 100.0)), printed_costs=750.0)
        result = operating_income(tree)
        self.assertIsNone(result.value)
        self.assertIs(result.status, Status.NOT_REPORTED)

    def test_equity_income_the_filing_reports_but_not_as_a_line_here_gets_a_caveat(self):
        tree = income_tree(extra=(("IncomeLossFromEquityMethodInvestmentsNetOfDividendsOrDistributions", 5.0,
                                   {"duration": True}),))
        self.assertIn("may still be inside operating income", operating_income(tree).chosen.reason)
        self.assertNotIn("may still be", operating_income(income_tree()).chosen.reason)
        removed_here = income_tree(revenue_parts=(("exco:EquityMethodIncomeFromAffiliates", 40.0), ("Revenue", 960.0)))
        self.assertNotIn("may still be", operating_income(removed_here).chosen.reason)

    def test_the_provenance_says_how_it_was_derived(self):
        from app.agents.specialized.financial_auditor.context.tagged.adapter import _provenance
        tree = income_tree()
        entry = _provenance(operating_income(tree), "income_statement", 2031, tree)
        self.assertEqual(entry["derived"], "derived from pre-tax income (removed: InterestExpense, "
                                           "NonoperatingIncomeExpense)")

    def test_printed_parts_of_revenue_that_are_other_or_affiliate_income_are_taken_out(self):
        axis = "srt:ProductOrServiceAxis"
        members = {(axis, "exco:SalesMember"): 940.0, (axis, "exco:OtherRevenueMember"): 25.0,
                   (axis, "exco:IncomeFromEquityAffiliatesMember"): 35.0}
        labels = {"exco:SalesMember": "Sales and other operating revenue", "exco:OtherRevenueMember": "Other income",
                  "exco:IncomeFromEquityAffiliatesMember": "Share of affiliates"}
        tree = make_tree({"income_statement": [("Revenues", 1000.0, {"members": members, "member_labels": labels}),
                                               *_rows()]}, _calcs())
        result = operating_income(tree)
        self.assertAlmostEqual(result.value / M, 190.0)  # 250 less other income 25 (label) and affiliates 35 (name)
        self.assertIn("Revenues [OtherRevenueMember]", result.chosen.reason)
        self.assertIn("Revenues [IncomeFromEquityAffiliatesMember]", result.chosen.reason)

    def test_an_operating_part_of_revenue_stays(self):
        axis = "srt:ProductOrServiceAxis"
        members = {(axis, "exco:ProductMember"): 700.0, (axis, "exco:ServiceMember"): 300.0}
        labels = {"exco:ProductMember": "Products", "exco:ServiceMember": "Other operating revenue"}
        tree = make_tree({"income_statement": [("Revenues", 1000.0, {"members": members, "member_labels": labels}),
                                               *_rows()]}, _calcs())
        self.assertAlmostEqual(operating_income(tree).value / M, 250.0)

    def test_a_printed_operating_income_line_is_never_replaced(self):
        tree = income_tree(extra=(("OperatingIncomeLoss", 250.0),))
        result = operating_income(tree)
        self.assertEqual((result.value / M, result.source), (250.0, "tag"))


class NonOperatingNameTests(unittest.TestCase):
    def test_names(self):
        for concept in ("us-gaap:InterestExpenseNonoperating", "us-gaap:InvestmentIncomeInterest",
                        "us-gaap:OtherNonoperatingIncomeExpense", "exco:NonoperatingIncome",
                        "us-gaap:IncomeLossFromEquityMethodInvestments",
                        "us-gaap:NetPeriodicDefinedBenefitsExpenseReversalOfExpenseExcludingServiceCostComponent",
                        "exco:InterestAndOtherFinancialCharges", "us-gaap:GainsLossesOnExtinguishmentOfDebt"):
            self.assertTrue(is_nonoperating(concept), concept)
        for concept in ("exco:CostsAndOperatingAndNonoperatingExpenses", "us-gaap:InterestIncomeOperating",
                        "us-gaap:CostOfRevenue", "exco:ProductionExpenses", "us-gaap:FinancingInterestExpense"):
            self.assertFalse(is_nonoperating(concept), concept)

    def test_a_finance_arm_keeps_interest_expense_but_not_interest_income(self):
        self.assertFalse(is_nonoperating("us-gaap:InterestExpense", finance_arm=True))
        self.assertTrue(is_nonoperating("us-gaap:InvestmentIncomeInterest", finance_arm=True))


if __name__ == "__main__":
    unittest.main()
