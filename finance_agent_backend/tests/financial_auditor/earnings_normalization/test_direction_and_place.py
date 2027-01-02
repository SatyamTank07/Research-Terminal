"""Direction and place of a one-off come from the filing: its links, its tags, its printed row; never from the judge."""

import unittest

from app.services.statement_tree import TreeFact
from tests.financial_auditor.earnings_normalization.one_off_filings import (
    NET,
    OPERATING,
    PRETAX,
    PRIOR_END,
    decide,
    decided,
    filing,
    item,
)

INSIDE, BELOW, UNKNOWN, AFTER_TAX = "operating_income", "below_operating_income", "place_unknown", "net_income"
NO_SIGN = "neither its tag nor its row says whether it raised or lowered profit"
DISAGREE = "its tags and its printed row disagree on whether it raised or lowered profit"


class TestDirection(unittest.TestCase):
    def test_the_tag_decides_whatever_the_judge_said(self):
        tree = filing(("AssetImpairmentCharges", 30, "Plant"))
        for said in ("inflated_reported_earnings", "depressed_reported_earnings"):
            self.assertEqual(decided(tree, "| Plant | 30 |", item(30, direction=said))[0], "lowered")

    def test_a_gain_printed_in_brackets_by_a_cash_flow_statement_raised_profit(self):
        tree = filing(("GainLossOnInvestments", 90, "Gains on equity stakes, net"))
        self.assertEqual(decided(tree, "| Gains on equity stakes, net | (90) |", item(90))[0], "raised")

    def test_a_negative_gain_or_loss_lowered_profit_and_a_negative_charge_raised_it(self):
        self.assertEqual(decided(filing(("GainLossOnInvestments", -90, "Stakes")), "| Stakes | (90) |", item(90))[0], "lowered")
        self.assertEqual(decided(filing(("RestructuringCharges", -5, "Plan")), "| Plan | (5) |", item(5))[0], "raised")

    def test_the_links_win_over_the_tags_name(self):
        tree = filing(("LicenseGain", 12, "License"), links=[(OPERATING, "LicenseGain", -1.0)])
        self.assertEqual(decided(tree, "| License | 12 |", item(12)), ("lowered", INSIDE))

    def test_links_that_lead_to_profit_with_both_signs_leave_the_direction_to_the_row(self):
        tree = filing(("RestructuringCharges", 12, "Plan"),
                      links=[("CostsAndExpenses", "RestructuringCharges", 1.0), (PRETAX, "RestructuringCharges", 1.0)])
        self.assertEqual(decided(tree, "| Plan | 12 |", item(12)), NO_SIGN)
        self.assertEqual(decided(tree, "| Plan charges | 12 |", item(12))[0], "lowered")

    def test_a_tag_and_a_row_that_contradict_each_other_reject_the_item(self):
        tree = filing(("RestructuringCharges", -12, "Restructuring charges"))
        self.assertEqual(decided(tree, "| Restructuring charges | 12 |", item(12)), DISAGREE)

    def test_without_tags_the_rows_words_decide_and_its_bracket_only_where_the_label_explains_it(self):
        for label, cell, expected in (
            ("Impairment of goodwill", "12", "lowered"), ("Gain on sale of a plant", "12", "raised"),
            ("(Gain) loss on sale", "(12)", "raised"), ("(Gain) loss on sale", "12", "lowered"),
            ("Loss (gain) on sale", "(12)", "raised"), ("Gain (loss) on sale", "(12)", "lowered"),
            ("Gain (loss) on sale", "12", "raised"),
        ):
            self.assertEqual(decided(None, f"| {label} | {cell} |", item(12, label))[0], expected, (label, cell))
        for label, cell in (("Impairment of goodwill", "(12)"), ("Gain on sale", "(12)"), ("Assets held for sale", "12"),
                            ("Income from operations before charges", "12")):
            self.assertEqual(decided(None, f"| {label} | {cell} |", item(12, label)), NO_SIGN, (label, cell))

    def test_amounts_that_are_no_event_of_the_years_profit_get_no_direction(self):
        for tag in ("GoodwillForeignCurrencyTranslationGainLoss", "PaymentsForRestructuring", "RestructuringReserveAccrualAdjustment1",
                    "DefinedBenefitPlanActuarialGainLoss", "OtherComprehensiveIncomeLossBeforeTax"):
            self.assertEqual(decided(filing((tag, 12, "Amount")), "| Amount | 12 |", item(12)), NO_SIGN, tag)

    def test_an_amount_tagged_only_for_another_year_or_as_a_balance_is_rejected(self):
        earlier = filing(("AssetImpairmentCharges", {PRIOR_END: 30}, "Plant"))
        balance = filing(("RestructuringReserve", 30, "Restructuring", {"duration": False}))
        for tree in (earlier, balance):
            self.assertEqual(decided(tree, "| Plant | 30 |", item(30)), "the filing gives this amount for another period than FY2031")
        self.assertEqual(decided(earlier, "| Plant | 30 |", item(30, year=2030))[0], "lowered")


class TestTaxTable(unittest.TestCase):
    """The table that explains the tax: more tax lowered profit, a relief raised it, and filers differ in their signs."""

    def sign(self, tag, value, cell):
        found = decided(filing((tag, value, "Ruling")), f"| Ruling | {cell} |", item(abs(value), "Ruling"))
        return found[0] if isinstance(found, tuple) else found

    def test_more_tax_lowered_profit_and_less_tax_raised_it(self):
        allowance = "IncomeTaxReconciliationChangeInDeferredTaxAssetsValuationAllowance"
        self.assertEqual(self.sign(allowance, 30, "30"), "lowered")
        self.assertEqual(self.sign(allowance, -30, "(30)"), "raised")

    def test_a_relief_is_tagged_the_other_way_round(self):
        self.assertEqual(self.sign("EffectiveIncomeTaxRateReconciliationDeductionsOtherAmount", 30, "(30)"), "raised")

    def test_a_bracket_that_contradicts_the_tag_gives_no_direction(self):
        self.assertIn("do not agree", self.sign("IncomeTaxReconciliationTaxSettlements", 30, "(30)"))


class TestPlace(unittest.TestCase):
    def test_the_filings_totals_win_over_the_usual_place(self):
        tree = filing(("RestructuringCharges", 56, "Restructuring"),
                      links=[("OtherNonoperatingIncomeExpense", "RestructuringCharges", -1.0)])
        self.assertEqual(decided(tree, "| Restructuring | 56 |", item(56)), ("lowered", BELOW))

    def test_a_cost_added_into_operating_income_through_a_subtotal_is_inside_it(self):
        tree = filing(("LegalCost", 7, "Court case"), links=[("CostsAndExpenses", "LegalCost", 1.0)])
        self.assertEqual(decided(tree, "| Court case | 7 |", item(7)), ("lowered", INSIDE))

    def test_reaching_pre_tax_income_past_no_operating_line_proves_nothing(self):
        tree = filing(("LegalCost", 7, "Court case"), links=[(PRETAX, "LegalCost", -1.0)], operating_line=False)
        self.assertEqual(decided(tree, "| Court case | 7 |", item(7)), ("lowered", UNKNOWN))

    def test_a_subtotal_named_before_non_operating_items_is_not_a_non_operating_line(self):
        between = "IncomeLossBeforeNonoperatingItems"
        tree = filing(("GainLossOnSaleOfPlants", 7, "Plants"), links=[(between, "GainLossOnSaleOfPlants", 1.0), (PRETAX, between, 1.0)],
                      operating_line=False)
        self.assertEqual(decided(tree, "| Plants | 7 |", item(7)), ("raised", UNKNOWN))

    def test_links_to_two_places_leave_it_unknown(self):
        tree = filing(("RestructuringCharges", 9, "Plan"), links=[("CostsAndExpenses", "RestructuringCharges", 1.0),
                                                                  ("OtherNonoperatingIncomeExpense", "RestructuringCharges", -1.0)])
        self.assertEqual(decided(tree, "| Plan | 9 |", item(9)), ("lowered", UNKNOWN))

    def test_without_links_the_kind_of_item_gives_the_usual_place(self):
        for tag, place in (
            ("GainsLossesOnExtinguishmentOfDebt", BELOW), ("GainLossOnInvestments", BELOW),
            ("EquityMethodInvestmentOtherThanTemporaryImpairment", BELOW), ("RestructuringCharges", INSIDE),
            ("ImpairmentOfIntangibleAssetsExcludingGoodwill", INSIDE), ("InventoryWriteDown", INSIDE),
            ("ImpairmentOfRealEstateInvestments", INSIDE), ("DisposalGroupNotDiscontinuedOperationLossGainOnWriteDown", UNKNOWN),
            ("GainLossOnSaleOfBusiness", UNKNOWN), ("LossFromLegalCase", UNKNOWN), ("BusinessCombinationAcquisitionRelatedCosts", UNKNOWN),
        ):
            self.assertEqual(decided(filing((tag, 8, "Amount")), "| Amount | 8 |", item(8))[1], place, tag)

    def test_a_write_down_has_no_usual_place_when_the_filing_prints_no_operating_income(self):
        tree = filing(("AssetImpairmentCharges", 8, "Plant"), operating_line=False)
        self.assertEqual(decided(tree, "| Plant | 8 |", item(8)), ("lowered", UNKNOWN))
        for printed, place in ((True, INSIDE), (False, UNKNOWN)):
            self.assertEqual(decided(None, "| Plant impairment | 8 |", item(8), operating_income_printed=printed)[1], place)

    def test_tax_items_and_amounts_after_tax_come_straight_off_net_income(self):
        ruling = filing(("IncomeTaxReconciliationTaxSettlements", -40, "Ruling"),
                        links=[("IncomeTaxExpenseBenefit", "IncomeTaxReconciliationTaxSettlements", 1.0)])
        self.assertEqual(decided(ruling, "| Ruling | (40) |", item(40)), ("raised", AFTER_TAX))
        sold = filing(("IncomeLossFromDiscontinuedOperationsNetOfTax", 40, "Sold business"),
                      links=[(NET, "IncomeLossFromDiscontinuedOperationsNetOfTax", 1.0)])
        self.assertEqual(decided(sold, "| Sold business | 40 |", item(40)), ("raised", AFTER_TAX))
        before = filing(("DiscontinuedOperationGainLossBeforeIncomeTax", 40, "Sold business"))
        self.assertEqual(decided(before, "| Sold business | 40 |", item(40)), ("raised", UNKNOWN))


class TestEvidence(unittest.TestCase):
    def test_of_two_rows_with_one_amount_the_label_picks_the_one_the_judge_meant(self):
        tree = filing(("AssetImpairmentCharges", 12, "Plant impairment"), ("GainLossOnInvestments", 12, "Gain on equity stakes"))
        table = "| Plant impairment | 12 |\n| Gain on equity stakes | 12 |"
        self.assertEqual(decided(tree, table, item(12, "Impairment of a plant")), ("lowered", INSIDE))
        self.assertEqual(decided(tree, table, item(12, "Equity stakes gain")), ("raised", BELOW))

    def test_a_charge_of_one_quarter_belongs_to_its_year(self):
        tree = filing(("Revenues", 1000, "Revenue"))
        tree.facts_by_concept["us-gaap:AssetImpairmentCharges"] = [TreeFact(
            "us-gaap:AssetImpairmentCharges", 30e6, "2031-10-01", "2031-12-31", {}, "iso4217:USD", -6, False, "30", "note", "Plant", "")]
        self.assertEqual(decided(tree, "| Plant | 30 |", item(30))[0], "lowered")

    def test_the_decision_carries_its_basis_and_keeps_the_item(self):
        (one,), _ = decide(filing(("AssetImpairmentCharges", 30, "Plant")), "| Plant | 30 |", item(30, "Plant write-down"))
        self.assertEqual((one.label, one.amount), ("Plant write-down", 30))
        self.assertEqual(one.basis, "It lowered profit by the filing's tag; the usual place of a write-down.")

    def test_a_rejected_item_keeps_what_the_judge_proposed(self):
        _, (one,) = decide(None, "| Assets held for sale | 30 |", item(30, "Assets held for sale"))
        self.assertEqual((one["label"], one["amount"], one["rejection"]), ("Assets held for sale", 30, NO_SIGN))


if __name__ == "__main__":
    unittest.main()
