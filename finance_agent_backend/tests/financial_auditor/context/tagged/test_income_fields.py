"""Income statement fields read as roles off the statement tree: position decides, tag families only hint."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, candidates
from tests.financial_auditor.context.tagged.trees import PERIOD_END, PRIOR_END, SHARES, M, make_tree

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


LEASE = "FinanceLeaseInterestExpense"
LEASE_CASH = "FinanceLeaseInterestPaymentOnLiability"
LEASE_TYPE = ("exco:LeaseTypeAxis", "exco:FinanceLeaseMember")
LOCATION_AXIS = "us-gaap:IncomeStatementLocationAxis"


def leases(*rows, printed=100, footnotes=None, statement=(), calcs=()):
    """A filing that prints interest expense and, in a lease note, the given rows."""
    return make_tree({IS: [("Revenues", 1000), ("InterestExpense", printed), *statement]}, calcs=calcs,
                     notes={"LeaseNote": [(c, v, {"chunk_id": "lease note", **(o[0] if o else {})}) for c, v, *o in rows]},
                     footnotes={"lease note": footnotes} if footnotes else None)


class LeaseInterestTests(unittest.TestCase):
    """Leases are not debt: finance-lease interest is taken out of the interest expense that holds it."""

    def resolved(self, tree):
        return resolve_filing(tree, [PERIOD_END])[("interest_expense", PERIOD_END)]

    def assert_gap(self, tree, words):
        result = self.resolved(tree)
        self.assertIsNone(result.value)
        self.assertIn(words, result.reason)

    def test_lease_interest_is_taken_out_of_the_printed_line(self):
        (candidate,) = candidates(leases((LEASE, 30), (LEASE_CASH, 29)), "interest_expense", PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (70, Source.DERIVED))
        self.assertIn("less finance-lease interest", candidate.reason)
        self.assertEqual(candidate.concepts, ("us-gaap:InterestExpense", f"us-gaap:{LEASE}"))

    def test_it_is_taken_out_of_a_line_read_from_a_note(self):
        tree = make_tree({IS: [("Revenues", 1000)]}, notes={
            "OtherIncome": [("InterestExpense", 100, {"chunk_id": "other income"})],
            "LeaseNote": [(LEASE, 30, {"chunk_id": "lease note"})]})
        (candidate,) = candidates(tree, "interest_expense", PERIOD_END)
        self.assertEqual(candidate.value / M, 70)
        self.assertIn("from a note", candidate.reason)

    def test_each_year_loses_its_own_lease_interest(self):
        tree = leases((LEASE, {PERIOD_END: 30, PRIOR_END: 10}), printed={PERIOD_END: 100, PRIOR_END: 80})
        self.assertEqual([c.value / M for c in candidates(tree, "interest_expense", PRIOR_END)], [70])

    def test_a_filing_without_lease_interest_keeps_its_line(self):
        for tree in (leases(), leases((LEASE, 0)), leases((LEASE, {PRIOR_END: 10})), leases((LEASE_CASH, 30))):
            (candidate,) = candidates(tree, "interest_expense", PERIOD_END)
            self.assertEqual((candidate.value / M, candidate.source), (100, Source.TAG))

    def test_lease_interest_on_a_line_of_its_own_is_not_taken_out(self):
        tree = leases((LEASE, 25), statement=[("exco:FinanceLeaseAndOtherInterestExpense", 30)])
        self.assertEqual(values(tree, "interest_expense"), [100])

    def test_a_lease_line_that_is_a_part_of_the_printed_total_is_taken_out(self):
        tree = leases((LEASE, 30), statement=[(LEASE, 30), ("InterestExpenseDebt", 70)],
                      calcs=[("InterestExpense", LEASE, 1.0), ("InterestExpense", "InterestExpenseDebt", 1.0)])
        self.assertEqual(values(tree, "interest_expense"), [70])

    def test_lease_interest_tagged_under_a_lease_type_or_its_statement_line_counts(self):
        for member in (LEASE_TYPE, (LOCATION_AXIS, "us-gaap:InterestExpenseMember")):
            self.assertEqual(values(leases((LEASE, None, {"members": {member: 30}})), "interest_expense"), [70])

    def test_lease_interest_of_one_segment_or_another_statement_line_does_not(self):
        for member in (("us-gaap:StatementBusinessSegmentsAxis", "exco:RetailMember"),
                       (LOCATION_AXIS, "us-gaap:CostOfSalesMember")):
            self.assertEqual(values(leases((LEASE, None, {"members": {member: 30}})), "interest_expense"), [100])

    def test_a_footnote_that_names_another_line_too_gives_no_value(self):
        row = (LEASE, 30, {"row_label": "Interest on lease liabilities (2)"})
        self.assert_gap(leases(row, footnotes={"2": "Included in interest expense and merchandise costs in the "
                                                    "consolidated statements of income."}), "merchandise costs")

    def test_a_footnote_that_names_interest_expense_only_changes_nothing(self):
        row = (LEASE, 30, {"row_label": "Interest on lease liabilities [c]"})
        text = "Interest on lease liabilities is reported in interest expense in our Consolidated Statements of Income."
        self.assertEqual(values(leases(row, footnotes={"c": text, "a": "Included in cost of sales."}),
                                "interest_expense"), [70])

    def test_lease_cash_far_below_the_cost_gives_no_value(self):
        own_tag = ("exco:FinanceLeasePaymentsForOperatingActivities", None, {"members": {LEASE_TYPE: 4}})
        for cash in ((LEASE_CASH, 4), own_tag):
            self.assert_gap(leases((LEASE, 30), cash), "operating cash flow")

    def test_different_amounts_for_the_year_give_no_value_but_a_rounded_copy_does(self):
        copy = lambda value: (LEASE, 30, {"members": {LEASE_TYPE: value}})
        self.assert_gap(leases(copy(20)), "different amounts")
        self.assertEqual(values(leases(copy(30.4)), "interest_expense"), [70])

    def test_lease_interest_not_below_the_printed_line_gives_no_value(self):
        self.assert_gap(leases((LEASE, 100)), "not smaller")


if __name__ == "__main__":
    unittest.main()
