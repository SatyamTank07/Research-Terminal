"""Events that the filing tells of in a paragraph only: on the list with their sentence, in the year the sentence gives,
never twice, and with the direction that tag and sentence agree on."""

import unittest

from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment, decide_direction_and_place
from app.agents.specialized.financial_auditor.modules.earnings_normalization.candidates import list_candidates
from app.agents.specialized.financial_auditor.modules.earnings_normalization.explanations import FiscalCalendar, printed_as
from tests.financial_auditor.context.tagged.trees import make_tree
from tests.financial_auditor.earnings_normalization.one_off_filings import IN_TEXT, PRIOR_END, YEAR, filing, with_text

PROFIT = {YEAR: 200.0, YEAR - 1: 180.0}
ASSET, PLAN, PLACE = "AssetAxis", "RestructuringPlanAxis", "IncomeStatementLocationAxis"


def listed(tree, profit=PROFIT):
    return list_candidates(tree, YEAR, profit)


def told(tag, value, **members):
    """A tag that stands in a paragraph, for the whole company or only for the members (axis=(member, value))."""
    split = {(axis, member): amount for axis, (member, amount) in members.items()}
    return (tag, value, "", {**IN_TEXT, "members": split})


def rows(tree):
    return {one.label: ({year: found.amount for year, found in one.years.items()}, one.part_of) for one in listed(tree)}


class TestOnTheList(unittest.TestCase):
    def test_an_amount_is_listed_with_its_sentence_and_its_paragraph(self):
        tree = with_text(filing(told("GainLossOnSaleOfBusiness", 40)), "We have plants.", "In 2031 we sold a plant at a gain of $40 million. It rained.")
        (one,) = listed(tree)
        self.assertEqual((one.label, one.years[YEAR].amount, one.years[YEAR].chunk_id), ("gain loss on sale of business", 40.0, "p1"))
        self.assertEqual(one.notes, ("In 2031 we sold a plant at a gain of $40 million.",))

    def test_without_a_sentence_about_the_event_it_is_left_out(self):
        for text in ("In 2031 we paid dividends of $40 million.", "We sold a plant.", "The sale brought $140 million."):
            self.assertEqual(listed(with_text(filing(told("GainLossOnSaleOfBusiness", 40)), text)), [], text)

    def test_amounts_that_are_not_of_the_years_profit_are_left_out(self):
        for text in ("We recorded impairment charges of $40 million to date.", "We expect to record an impairment of $40 million.",
                     "An impairment of $40 million, net of tax, was recorded.",
                     "The impairment of $40 million was booked to additional paid-in capital."):
            self.assertEqual(listed(with_text(filing(told("AssetImpairmentCharges", 40)), text)), [], text)

    def test_a_plans_total_over_several_years_is_not_an_amount_of_one(self):
        tree = make_tree({"income_statement": [("NetIncomeLoss", 176)]}, notes={"Note": [
            ("RestructuringCharges", 30, {**IN_TEXT, "members": {(PLAN, "PlanMember"): {"2031-12-31": 12, PRIOR_END: 18}}})]})
        tree = with_text(tree, "Restructuring charges were $30 million, of which $18 million in 2030 and $12 million in 2031.")
        self.assertEqual([one.label for one in listed(tree)], ["restructuring charges (plan)"])

    def test_the_line_of_the_statement_is_no_event_of_its_own(self):
        tree = filing(told("RestructuringCharges", None, **{PLACE: ("CostOfSalesMember", 15)}), told("SeveranceCosts1", 40),
                      told("RestructuringCharges", 40, **{PLACE: ("SellingMember", 25)}))
        tree = with_text(tree, "Restructuring charges were $40 million, $15 million in cost of sales and $25 million in selling.")
        self.assertEqual([one.years[YEAR].amount for one in listed(tree)], [40.0])


class TestTheYear(unittest.TestCase):
    def years(self, *paragraphs, value=40):
        return [list(one.years) for one in listed(with_text(filing(told("AssetImpairmentCharges", value)), *paragraphs))]

    def test_the_sentence_wins_over_the_tag(self):
        self.assertEqual(self.years("In 2030 we recorded an impairment of $40 million."), [[YEAR - 1]])
        self.assertEqual(self.years("In fiscal 2030 due to a fire an impairment of $40 million was recorded."), [[YEAR - 1]])

    def test_the_tag_stands_where_the_sentence_names_no_year_or_also_its_own(self):
        self.assertEqual(self.years("We recorded an impairment of $40 million."), [[YEAR]])
        self.assertEqual(self.years("Impairments were $40 million in 2031 and $3 million in 2030."), [[YEAR]])

    def test_a_sentence_with_one_year_says_more_than_one_that_compares_several(self):
        self.assertEqual(self.years("The change is due to an impairment of $40 million in 2030 and higher costs in 2031.",
                                    "We recorded an impairment of $40 million in 2030."), [[YEAR - 1]])

    def test_an_unclear_year_or_one_outside_the_audit_is_left_out(self):
        self.assertEqual(self.years("Of the impairment of $40 million, parts fell into 2029 and 2030."), [])
        self.assertEqual(self.years("In 2024 we recorded an impairment of $40 million."), [])

    def test_the_year_in_a_plans_name_is_not_the_year_of_the_amount(self):
        self.assertEqual(self.years("Under the 2030 Closure Plan we recorded an impairment of $40 million."), [[YEAR]])

    def test_a_fiscal_year_may_be_named_after_the_year_it_began_in(self):
        tree = with_text(make_tree({"income_statement": [("NetIncomeLoss", 176)]}, period_end="2031-01-31"), "In fiscal 2030 sales rose. Fiscal 2030 was good.")
        calendar = FiscalCalendar(tree, 2031, {2031, 2030})
        self.assertEqual(calendar.years_named("in fiscal 2030"), {2031})
        self.assertEqual(calendar.years_named("in the summer of 2030"), {2031, 2030})  # January 2030 is in the year before


class TestNeverTwice(unittest.TestCase):
    def test_a_sentence_that_repeats_a_printed_row_adds_no_row(self):
        tree = with_text(filing(("RestructuringCharges", 43.4, "Plans"), told("SeveranceCosts1", 43)), "Severance in 2031 was $43 million.")
        self.assertEqual(rows(tree), {"Plans": ({YEAR: 43.4}, None)})

    def test_one_event_out_of_a_row_is_a_part_of_it(self):
        tree = filing(("AssetImpairmentCharges", 90, "Impairments"), told("ImpairmentOfIntangibleAssetsExcludingGoodwill", 40))
        found = rows(with_text(tree, "An impairment of $40 million hit a brand."))
        self.assertEqual(found["impairment of intangible assets excluding goodwill"], ({YEAR: 40.0}, "c1"))

    def test_an_amount_that_the_notes_of_a_row_give_is_a_part_of_it_even_if_larger(self):
        tree = filing(("OtherGainsLossesRelatedToLitigationSettlement", 30, "Settlements (1)"), told("GainLossOnTerminationOfLease", 40))
        tree = with_text(tree, "(1) It holds a gain of $40 million on the termination of a lease and a loss of $10 million.", note="| Settlements (1) | 30 |")
        found = rows(tree)
        self.assertEqual(found["gain loss on termination of lease"], ({YEAR: 40.0}, "c2"))
        self.assertEqual(found["Settlements (1)"][1], None)

    def test_every_row_that_may_hold_the_amount_is_named(self):
        tree = filing(("RestructuringCostsAndAssetImpairmentCharges", 60, "Total charges"),
                      ("AssetImpairmentCharges", 90, "Impairments", {"chunk_id": "cash_flow"}),
                      told("ImpairmentOfIntangibleAssetsExcludingGoodwill", 40), cash_flow=True)
        found = {one.label: one for one in listed(with_text(tree, "An impairment of $40 million hit a brand."))}
        brand = found["impairment of intangible assets excluding goodwill"]
        self.assertEqual({brand.part_of, *brand.may_be_in}, {found["Total charges"].id, found["Impairments"].id})

    def test_a_net_cash_flow_row_names_the_larger_event_it_offsets(self):
        tree = filing(("GainLossOnSaleOfOtherAssets", 30, "Gains, net", {"chunk_id": "cash_flow"}), told("GainLossOnSaleOfBusiness", 80),
                      cash_flow=True)
        found = {one.label: one for one in listed(with_text(tree, "We sold a business at a gain of $80 million."))}
        self.assertEqual(found["Gains, net"].nets, (found["gain loss on sale of business"].id,))
        printed = filing(("GainLossOnSaleOfOtherAssets", 30, "Gains, net"), told("GainLossOnSaleOfBusiness", 80))
        found = {one.label: one for one in listed(with_text(printed, "We sold a business at a gain of $80 million."))}
        self.assertEqual(found["Gains, net"].nets, ())

    def test_a_gain_is_no_part_of_a_charge(self):
        tree = filing(("LossOnSaleOfBusiness", 90, "Loss on sale"), told("GainOnSaleOfPlant", 40))
        self.assertIsNone(rows(with_text(tree, "We sold a plant at a gain of $40 million."))["gain on sale of plant"][1])

    def test_a_narrower_group_is_a_part_of_the_wider_one(self):
        wide, narrow = {(ASSET, "DrugsMember"): 60}, {(ASSET, "DrugsMember"): 45}
        tree = make_tree({"income_statement": [("NetIncomeLoss", 176)]}, notes={"Note": [
            ("AssetImpairmentCharges", None, {**IN_TEXT, "members": wide}), ("GoodwillImpairmentLoss", None, {**IN_TEXT, "members": narrow})]})
        found = rows(with_text(tree, "Impairment charges were $60 million, $45 million of it for goodwill."))
        self.assertEqual(found["goodwill impairment loss (drugs)"][1], "c1")


class TestDirection(unittest.TestCase):
    def decided(self, tag, value, text, label=None, year=YEAR):
        tree = with_text(filing(told(tag, value)), text)
        (one,) = listed(tree)
        proposed = NormalizationAdjustment(fiscal_year=year, label=label or one.label, amount=abs(value), source_chunk_id="p0", listed=True,
                                           direction="inflated_reported_earnings", affects="operating_income", rationale="Said.")
        accepted, rejected = decide_direction_and_place([proposed], tree, YEAR, tree.texts, True)
        return rejected[0]["rejection"] if rejected else "raised" if accepted[0].signed_effect > 0 else "lowered"

    def test_tag_and_sentence_agree(self):
        self.assertEqual(self.decided("GainLossOnSaleOfBusiness", 40, "We sold a plant and recognized a gain of $40 million."), "raised")
        self.assertEqual(self.decided("GainLossOnSaleOfBusiness", -40, "We sold a plant and recognized a loss of $40 million."), "lowered")
        self.assertEqual(self.decided("LitigationSettlementExpense", 40, "We recorded $40 million of expense for a lawsuit."), "lowered")

    def test_a_silent_sentence_leaves_it_to_the_tag(self):
        self.assertEqual(self.decided("RestructuringCharges", 40, "For restructuring we recognized $40 million in 2031."), "lowered")

    def test_a_sentence_that_says_the_opposite_rejects_the_item(self):
        for text in ("The sale of a plant brought a loss of $40 million.", "We reversed a gain of $40 million on the sale."):
            self.assertIn("disagree", self.decided("GainLossOnSaleOfBusiness", 40, text), text)
        self.assertIn("disagree", self.decided("LitigationSettlementExpense", 40, "We reversed $40 million reserved for the litigation."))

    def test_the_item_keeps_the_year_of_its_sentence(self):
        self.assertEqual(self.decided("AssetImpairmentCharges", 40, "In 2030 we recorded an impairment of $40 million.", year=YEAR - 1), "lowered")

    def test_a_tax_line_needs_a_sentence_that_agrees(self):
        tag = "acme:EffectiveIncomeTaxRateReconciliationLitigationDecisionAmount"
        self.assertEqual(self.decided(tag, -40, "We recorded a tax benefit of $40 million due to a court opinion."), "raised")
        self.assertIn("do not agree", self.decided(tag, 40, "We recorded a tax benefit of $40 million due to a court opinion."))
        self.assertIn("do not agree", self.decided(tag, -40, "A court opinion changed taxes by $40 million."))


class TestPrintedAmounts(unittest.TestCase):
    def test_millions_and_billions(self):
        for amount, text in ((720.0, "$720 million"), (40.9, "$ 40.9 million"), (7000.0, "$7.0 billion"), (7000.0, "$7 billion"),
                             (2500.0, "$2.5 billion"), (1274.0, "$1,274 million"), (1274.0, "$1.274 billion")):
            self.assertTrue(printed_as(amount).search(text), (amount, text))
        for amount, text in ((720.0, "$1,720 million"), (1274.0, "$1.3 billion"), (40.9, "$41 million"), (40.0, "$40 billion"), (7000.0, "$7.4 billion")):
            self.assertFalse(printed_as(amount).search(text), (amount, text))


if __name__ == "__main__":
    unittest.main()
