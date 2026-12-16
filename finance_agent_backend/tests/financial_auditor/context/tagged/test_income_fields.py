"""Income statement fields read as roles off the statement tree: position decides, tag families only hint."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, candidates
from tests.financial_auditor.context.tagged.trees import PERIOD_END, SHARES, M, make_tree

IS = "income_statement"


def values(tree, field):
    return [c.value / M for c in candidates(tree, field, PERIOD_END)]


def simple_income(extra=(), calcs=()):
    rows = [("Revenues", 1000), ("CostOfRevenue", 600), ("GrossProfit", 400), ("OperatingExpenses", 100),
            ("OperatingIncomeLoss", 300), ("InterestExpenseNonoperating", 20),
            ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", 280),
            ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 210),
            ("WeightedAverageNumberOfDilutedSharesOutstanding", 50, SHARES)] + list(extra)
    pretax = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
    base = [("NetIncomeLoss", pretax, 1.0), ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)]
    return make_tree({IS: rows}, calcs=base + list(calcs))


class EveryFieldIsDeclaredTests(unittest.TestCase):
    def test_the_income_statement_fields_are_declared(self):
        for name in ("revenue", "cost_of_revenue", "gross_profit", "operating_expenses", "operating_income",
                     "interest_income", "interest_expense", "pretax_income", "income_tax_expense", "net_income_total",
                     "net_income", "weighted_diluted_shares"):
            self.assertIn(name, FIELD_ROLES)


class RevenueTests(unittest.TestCase):
    def test_a_plain_top_line(self):
        self.assertEqual(values(simple_income(), "revenue"), [1000])
        self.assertIs(candidates(simple_income(), "revenue", PERIOD_END)[0].source, Source.TAG)

    def test_a_revenue_parent_over_contract_revenue_and_other_income_wins(self):
        tree = make_tree({IS: [("RevenueFromContractWithCustomerExcludingAssessedTax", 706), ("OtherIncome", 7),
                               ("Revenues", 713)]},
                         calcs=[("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", 1.0),
                                ("Revenues", "OtherIncome", 1.0)])
        self.assertEqual(values(tree, "revenue"), [713])

    def test_equity_and_nonoperating_income_inside_a_revenues_total_are_taken_out(self):
        tree = make_tree({IS: [("RevenueFromContractWithCustomerExcludingAssessedTax", 184),
                               ("exco:EquityMethodInvestmentIncome", 3), ("exco:NonoperatingIncome", 2),
                               ("Revenues", 189)]},
                         calcs=[("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", 1.0),
                                ("Revenues", "exco:EquityMethodInvestmentIncome", 1.0),
                                ("Revenues", "exco:NonoperatingIncome", 1.0)])
        (candidate,) = candidates(tree, "revenue", PERIOD_END)
        self.assertEqual(candidate.value / M, 184)
        self.assertIs(candidate.source, Source.SUM)

    def test_printed_members_of_equity_and_other_income_are_taken_out_of_a_total_revenues_line(self):
        axis = "srt:ProductOrServiceAxis"
        members = {(axis, "exco:SalesAndOperatingRevenueMember"): 320, (axis, "exco:IncomeFromEquityAffiliatesMember"): 7,
                   (axis, "exco:OtherIncomeMember"): 5}
        tree = make_tree({IS: [("Revenues", 332, {"members": members})]})
        self.assertEqual(values(tree, "revenue"), [320])

    def test_a_part_printed_as_other_income_is_taken_out_whatever_its_member_name(self):
        axis = "srt:ProductOrServiceAxis"
        members = {(axis, "exco:SalesAndOperatingRevenueMember"): 320, (axis, "exco:IncomeFromEquityAffiliatesMember"): 7,
                   (axis, "exco:OtherRevenueMember"): 5}
        labels = {"exco:OtherRevenueMember": "Other income"}
        tree = make_tree({IS: [("Revenues", 332, {"members": members, "member_labels": labels})]})
        self.assertEqual(values(tree, "revenue"), [320])

    def test_other_revenue_printed_as_revenue_stays_in(self):
        axis = "srt:ProductOrServiceAxis"
        members = {(axis, "exco:SalesAndOperatingRevenueMember"): 320, (axis, "exco:IncomeFromEquityAffiliatesMember"): 7,
                   (axis, "exco:OtherRevenueMember"): 5}
        labels = {"exco:OtherRevenueMember": "Other revenues"}
        tree = make_tree({IS: [("Revenues", 332, {"members": members, "member_labels": labels})]})
        self.assertEqual(values(tree, "revenue"), [325])

    def test_a_percentage_line_is_never_revenue(self):
        tree = make_tree({IS: [("Revenues", 1000), ("exco:RevenuePercent", 100, {"unit": "xbrli:pure"})]})
        self.assertEqual(values(tree, "revenue"), [1000])

    def test_a_company_made_top_line_with_revenue_words(self):
        tree = make_tree({IS: [("exco:TotalNetRevenues", 500), ("CostOfRevenue", 300)]})
        (candidate,) = candidates(tree, "revenue", PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (500, Source.COMPANY_TAG))


class PretaxAndTaxTests(unittest.TestCase):
    def test_pretax_is_the_line_tax_is_subtracted_from(self):
        self.assertEqual(values(simple_income(), "pretax_income"), [280])

    def test_equity_income_added_after_tax_is_not_pretax(self):
        tree = make_tree({IS: [("IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments", 4140),
                               ("IncomeTaxExpenseBenefit", -103), ("IncomeLossFromEquityMethodInvestments", 26),
                               ("ProfitLoss", 4269)]},
                         calcs=[("ProfitLoss", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments", 1.0),
                                ("ProfitLoss", "IncomeTaxExpenseBenefit", -1.0),
                                ("ProfitLoss", "IncomeLossFromEquityMethodInvestments", 1.0)])
        self.assertEqual(values(tree, "pretax_income"), [4140])

    def test_a_company_made_pretax_tag_is_found_by_its_position(self):
        tree = make_tree({IS: [("exco:EarningsBeforeTaxes", 900), ("IncomeTaxExpenseBenefit", 200), ("NetIncomeLoss", 700)]},
                         calcs=[("NetIncomeLoss", "exco:EarningsBeforeTaxes", 1.0),
                                ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)])
        self.assertEqual(values(tree, "pretax_income"), [900])

    def test_without_calculation_links_pretax_is_the_value_line_printed_above_tax(self):
        tree = make_tree({IS: [("OperatingIncomeLoss", 950), ("exco:EarningsBeforeTaxes", 900),
                               ("IncomeTaxExpenseBenefit", 200), ("NetIncomeLoss", 700)]})
        self.assertEqual(values(tree, "pretax_income"), [900])

    def test_a_tax_benefit_keeps_its_sign_and_a_negated_label_changes_nothing(self):
        negated = {"preferred_label": "http://www.xbrl.org/2009/role/negatedLabel"}
        tree = make_tree({IS: [("IncomeTaxExpenseBenefit", -103, negated)]})
        self.assertEqual(values(tree, "income_tax_expense"), [-103])


class NetIncomeTests(unittest.TestCase):
    def test_total_is_profit_loss_and_attributable_is_net_income_loss(self):
        tree = make_tree({IS: [("ProfitLoss", 100), ("NetIncomeLossAttributableToNoncontrollingInterest", 10),
                               ("NetIncomeLoss", 90)]})
        self.assertEqual(values(tree, "net_income_total"), [100])
        self.assertEqual(values(tree, "net_income"), [90])

    def test_without_minority_interests_net_income_is_also_the_total(self):
        self.assertEqual(values(simple_income(), "net_income_total"), [210])

    def test_with_a_minority_line_and_no_total_line_there_is_no_total_candidate(self):
        tree = make_tree({IS: [("NetIncomeLossAttributableToNoncontrollingInterest", 10), ("NetIncomeLoss", 90)]})
        self.assertEqual(values(tree, "net_income_total"), [])

    def test_a_total_printed_only_on_the_cash_flow_statement_is_the_total(self):
        # The minority share netted inside another income line: the income statement prints only the attributable
        # net income; the cash flow statement starts from the consolidated total.
        tree = make_tree({IS: [("NetIncomeLoss", 90)], "cash_flow": [("ProfitLoss", 93)]})
        self.assertEqual(values(tree, "net_income_total"), [93])
        results = resolve_filing(tree, [PERIOD_END])
        self.assertEqual(results[("net_income", PERIOD_END)].value / M, 90)  # not gapped by an assumed zero minority
        self.assertEqual(results[("net_income_total", PERIOD_END)].value / M, 93)

    def test_a_total_tagged_only_in_the_equity_statement_is_the_total(self):
        tree = make_tree({IS: [("NetIncomeLoss", 90)], "cash_flow": [("NetIncomeLoss", 90)]},
                         notes={"EquityStatement": [("ProfitLoss", 93)]})
        self.assertEqual(values(tree, "net_income_total"), [93])
        results = resolve_filing(tree, [PERIOD_END])
        self.assertEqual(results[("net_income", PERIOD_END)].value / M, 90)

    def test_attributable_falls_back_to_the_common_shareholders_line(self):
        tree = make_tree({IS: [("ProfitLoss", 100), ("NetIncomeLossAttributableToNoncontrollingInterest", -2),
                               ("NetIncomeLossAvailableToCommonStockholdersBasic", 102)]})
        self.assertEqual(values(tree, "net_income"), [102])


class OtherIncomeStatementLineTests(unittest.TestCase):
    def test_operating_income_is_the_printed_line_and_never_derived(self):
        self.assertEqual(values(simple_income(), "operating_income"), [300])
        tree = make_tree({IS: [("Revenues", 1000), ("CostsAndExpenses", 800)]})
        self.assertEqual(values(tree, "operating_income"), [])

    def test_cost_gross_profit_and_operating_expenses(self):
        tree = simple_income()
        self.assertEqual((values(tree, "cost_of_revenue"), values(tree, "gross_profit"), values(tree, "operating_expenses")),
                         ([600], [400], [100]))

    def test_the_outermost_cost_line_wins_over_its_parts(self):
        tree = make_tree({IS: [("CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", 16),
                               ("exco:AmortizationInCost", 1), ("CostOfGoodsAndServicesSold", 17)]},
                         calcs=[("CostOfGoodsAndServicesSold", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", 1.0),
                                ("CostOfGoodsAndServicesSold", "exco:AmortizationInCost", 1.0)])
        self.assertEqual(values(tree, "cost_of_revenue"), [17])

    def test_interest_expense_leaves_finance_lease_interest_out(self):
        tree = make_tree({IS: [("InterestExpenseDebt", 2318), ("exco:FinanceLeaseInterestExpense", 481),
                               ("InvestmentIncomeInterest", 368)]})
        self.assertEqual(values(tree, "interest_expense"), [2318])
        self.assertEqual(values(tree, "interest_income"), [368])

    def test_interest_expense_comes_from_a_note_when_the_statement_has_none(self):
        tree = make_tree({IS: [("Revenues", 1000)]}, notes={"InterestNote": [("InterestExpense", 45)]})
        (candidate,) = candidates(tree, "interest_expense", PERIOD_END)
        self.assertEqual(candidate.value / M, 45)
        self.assertIn("note", candidate.reason)

    def test_diluted_shares_from_the_statement_or_the_earnings_per_share_note(self):
        self.assertEqual(values(simple_income(), "weighted_diluted_shares"), [50])
        tree = make_tree({IS: [("Revenues", 1000)]},
                         notes={"EpsNote": [("WeightedAverageNumberOfDilutedSharesOutstanding", 51, SHARES)]})
        self.assertEqual(values(tree, "weighted_diluted_shares"), [51])

    def test_two_different_lines_for_one_role_give_two_candidates(self):
        tree = make_tree({IS: [("InterestExpense", 20), ("InterestExpenseNonoperating", 25)]})
        self.assertEqual(sorted(values(tree, "interest_expense")), [20, 25])

    def test_no_income_statement_gives_no_candidates(self):
        tree = make_tree({"balance_sheet": [("Assets", 10)]})
        self.assertEqual(values(tree, "revenue"), [])


if __name__ == "__main__":
    unittest.main()
