"""The list of amounts that may be one-offs: which tags are on it, per year, and which row holds which."""

import unittest

from app.agents.specialized.financial_auditor.modules.earnings_normalization.candidates import is_event, list_candidates
from app.agents.specialized.financial_auditor.modules.earnings_normalization.thresholds import MAX_CANDIDATES
from tests.financial_auditor.earnings_normalization.one_off_filings import PERIOD_END, PRIOR_END, YEAR, filing

PROFIT = {YEAR: 200.0, YEAR - 1: 180.0}


def listed(tree, profit=PROFIT):
    return list_candidates(tree, YEAR, profit)


def split(axis, member, value):
    return {"members": {(axis, member): value}, "member_labels": {member: "Charges"}}


def amounts(candidate):
    return {year: found.amount for year, found in candidate.years.items()}


class TestWhichTagsAreEvents(unittest.TestCase):
    def test_events(self):
        for tag in ("GoodwillImpairmentLoss", "RestructuringCharges", "GainLossOnSaleOfBusiness", "GainsLossesOnExtinguishmentOfDebt",
                    "GainLossRelatedToLitigationSettlement", "acme:GainOnContractTermination", "BusinessCombinationAcquisitionRelatedCosts",
                    "BusinessCombinationContingentConsiderationArrangementsChangeInAmountOfContingentConsiderationLiability1",
                    "ImpairmentOfIntangibleAssetsExcludingGoodwill", "AssetWriteOffs",
                    "EffectiveIncomeTaxRateReconciliationTaxSettlementsAmount",
                    "EffectiveIncomeTaxRateReconciliationChangeInDeferredTaxAssetsValuationAllowanceAmount"):
            self.assertTrue(is_event(tag), tag)

    def test_not_events(self):
        for tag in ("SellingGeneralAndAdministrativeExpense", "RestructuringReserve", "PaymentsForRestructuring",
                    "ProceedsFromSaleOfBusiness", "IncomeLossFromEquityMethodInvestments", "RestructuringAndRelatedCostExpectedCost1",
                    "OtherComprehensiveIncomeLossReclassificationAdjustmentGainLossOnSale", "DerivativeGainLossOnDerivativeNet",
                    "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost", "DefinedBenefitPlanRecognizedNetGainLossDueToSettlements1",
                    "DisposalGroupIncludingDiscontinuedOperationCostsOfGoodsSold", "IncomeTaxReconciliationStateAndLocalIncomeTaxes",
                    "CashProvidedByUsedInOperatingActivitiesDiscontinuedOperations", "ForeignCurrencyTransactionGainLossBeforeTax"):
            self.assertFalse(is_event(tag), tag)


class TestTheList(unittest.TestCase):
    def test_a_row_shows_every_year_with_the_filings_own_amount_and_source(self):
        tree = filing(("RestructuringCharges", {PERIOD_END: 30, PRIOR_END: 25}, "Restructuring"))
        (one,) = listed(tree)
        self.assertEqual((one.id, one.label, amounts(one)), ("c1", "Restructuring", {YEAR: 30.0, YEAR - 1: 25.0}))
        self.assertEqual({found.chunk_id for found in one.years.values()}, {"note"})

    def test_an_event_of_an_older_year_alone_is_listed(self):
        (one,) = listed(filing(("GoodwillImpairmentLoss", {PRIOR_END: 40}, "Goodwill impairment")))
        self.assertEqual(amounts(one), {YEAR - 1: 40.0})

    def test_a_loss_is_listed_by_its_size(self):
        (one,) = listed(filing(("GainLossOnSaleOfBusiness", -50, "Loss on sale")))
        self.assertEqual(amounts(one), {YEAR: 50.0})

    def test_a_small_amount_is_left_out_unless_another_year_is_large(self):
        self.assertEqual(listed(filing(("RestructuringCharges", 3, "Restructuring"))), [])
        (one,) = listed(filing(("RestructuringCharges", {PERIOD_END: 3, PRIOR_END: 25}, "Restructuring")))
        self.assertEqual(amounts(one), {YEAR: 3.0, YEAR - 1: 25.0})

    def test_the_largest_share_of_profit_comes_first(self):
        tree = filing(("RestructuringCharges", 10, "Restructuring"), ("GoodwillImpairmentLoss", 90, "Goodwill"))
        self.assertEqual([one.label for one in listed(tree)], ["Goodwill", "Restructuring"])

    def test_a_year_without_a_profit_figure_is_left_out(self):
        tree = filing(("RestructuringCharges", {PERIOD_END: 30, PRIOR_END: 25}, "Restructuring"))
        self.assertEqual(amounts(listed(tree, {YEAR: 200.0, YEAR - 1: None})[0]), {YEAR: 30.0})

    def test_a_loss_making_year_still_measures_by_its_size(self):
        self.assertEqual(len(listed(filing(("RestructuringCharges", 30, "Restructuring")), {YEAR: -200.0})), 1)

    def test_the_same_amount_under_two_tags_is_one_row(self):
        tree = filing(("RestructuringCharges", 30, "Restructuring"), ("RestructuringCosts", 30, "Restructuring, non-cash"))
        self.assertEqual(len(listed(tree)), 1)

    def test_the_list_has_an_end(self):
        rows = [(f"acme:ImpairmentOfPlant{'X' * number}", 20 + number, f"Plant {number}") for number in range(MAX_CANDIDATES + 5)]
        self.assertEqual(len(listed(filing(*rows))), MAX_CANDIDATES)

    def test_no_tags_no_list(self):
        self.assertEqual(listed(None), [])


class TestPartsAndWholes(unittest.TestCase):
    def test_an_amount_for_one_plan_is_a_part_of_the_whole(self):
        tree = filing(("RestructuringCharges", 30, "Total", split("us-gaap:RestructuringPlanAxis", "acme:NorthPlanMember", 20)))
        whole, part = listed(tree)
        self.assertEqual((part.label, part.part_of, whole.part_of), ("Charges (north plan)", whole.id, None))

    def test_a_linked_total_holds_its_parts(self):
        tree = filing(("RestructuringCostsAndAssetImpairmentCharges", 50, "Total"), ("GoodwillImpairmentLoss", 40, "Goodwill"),
                      links=[("RestructuringCostsAndAssetImpairmentCharges", "GoodwillImpairmentLoss", 1.0)])
        whole, part = listed(tree)
        self.assertEqual(part.part_of, whole.id)

    def test_a_cash_flow_line_that_repeats_an_event_is_a_part_of_the_row_printed_elsewhere(self):
        def rows(cash, note):
            cash_flow = ("AssetImpairmentCharges", cash, "Write-downs", {"chunk_id": "cash_flow"})
            return listed(filing(("RestructuringSettlementAndImpairmentProvisions", note, "Write-downs and closures"), cash_flow,
                                 cash_flow=True))
        note, cash = rows({PERIOD_END: 40, PRIOR_END: 30}, {PERIOD_END: 50, PRIOR_END: 35})
        self.assertEqual((cash.label, cash.part_of, note.part_of), ("Write-downs", note.id, None))
        for cash, note in (({PERIOD_END: 40, PRIOR_END: 30}, {PERIOD_END: 50}), ({PERIOD_END: 40, PRIOR_END: 30}, {PERIOD_END: 50, PRIOR_END: 20})):
            self.assertEqual({one.part_of for one in rows(cash, note)}, {None})  # not in every year, so nothing says it is the same

    def test_a_segment_split_is_not_listed_again(self):
        tree = filing(("RestructuringCharges", 30, "Total", split("us-gaap:StatementBusinessSegmentsAxis", "acme:NorthMember", 20)))
        self.assertEqual([one.label for one in listed(tree)], ["Total"])


if __name__ == "__main__":
    unittest.main()
