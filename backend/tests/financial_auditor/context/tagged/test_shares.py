"""Share counts: period-end shares outstanding at the balance sheet date and the fiscal year's weighted diluted
shares; the derivations (issued less treasury, share classes, basic for diluted) come from the backup."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, candidates
from app.services.statement_tree import TreeFact
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

SHARE = {"duration": False, "unit": "xbrli:shares"}
PER_SHARE = {"unit": "iso4217:USD/xbrli:shares", "decimals": 2}
EQUITY_AXIS = "us-gaap:StatementEquityComponentsAxis"
CLASS_AXIS = "us-gaap:StatementClassOfStockAxis"
OUTSTANDING = "period_end_shares_outstanding"
DILUTED = "weighted_diluted_shares"


def counts(*rows):
    """A note role of balance-sheet-date share counts: (concept, millions[, members])."""
    out = []
    for concept, value, *members in rows:
        options = dict(SHARE)
        if members:
            options["members"] = members[0]
        out.append((concept, value, options))
    return out


def shares_tree(notes=None, income=(), extra_facts=()):
    statements = {"income_statement": [("Revenues", 1000.0), ("NetIncomeLoss", 100.0), *income],
                  "balance_sheet": [("Assets", 900.0), ("LiabilitiesAndStockholdersEquity", 900.0)]}
    return make_tree(statements, notes=notes, extra_facts=extra_facts)


def values(found):
    return [round(c.value / M, 3) for c in found]


def fact(concept, value, start, end, unit="xbrli:shares", decimals=-6):
    return TreeFact(concept, value, start, end, {}, unit, decimals, False, str(value), None, "", "")


class PeriodEndSharesTests(unittest.TestCase):
    def test_the_balance_sheet_date_count(self):
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesOutstanding", 700.0))})
        self.assertEqual(values(candidates(tree, OUTSTANDING, PERIOD_END)), [700.0])

    def test_a_cover_page_count_is_never_used(self):
        cover = [fact("dei:EntityCommonStockSharesOutstanding", 690.0 * M, None, "2032-02-10"),
                 fact("dei:EntityCommonStockSharesOutstanding", 695.0 * M, None, PERIOD_END)]
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesOutstanding", 700.0))}, extra_facts=cover)
        self.assertEqual(values(candidates(tree, OUTSTANDING, PERIOD_END)), [700.0])
        self.assertEqual(values(candidates(shares_tree(extra_facts=cover), OUTSTANDING, PERIOD_END)), [])

    def test_the_equity_statement_common_stock_count(self):
        tree = shares_tree({"EquityStatement": counts(
            ("CommonStockSharesOutstanding", None, {(EQUITY_AXIS, "us-gaap:CommonStockMember"): 650.0}))})
        self.assertEqual(values(candidates(tree, OUTSTANDING, PERIOD_END)), [650.0])

    def test_an_equity_statement_count_equal_to_issued_while_treasury_shares_exist_is_not_outstanding(self):
        tree = shares_tree({"EquityStatement": counts(
            ("CommonStockSharesOutstanding", None, {(EQUITY_AXIS, "us-gaap:CommonStockMember"): 800.0})),
            "Parenthetical": counts(("CommonStockSharesIssued", 800.0), ("TreasuryStockCommonShares", 50.0))})
        self.assertEqual(values(candidates(tree, OUTSTANDING, PERIOD_END)), [])

    def test_with_no_outstanding_count_issued_less_treasury(self):
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesIssued", 1660.6), ("TreasuryStockCommonShares", 950.0))})
        self.assertEqual(values(candidates(tree, OUTSTANDING, PERIOD_END)), [])
        (derived,) = backup_candidates(tree, FIELD_ROLES[OUTSTANDING], PERIOD_END)
        self.assertEqual((round(derived.value / M, 3), derived.source), (710.6, Source.DERIVED))

    def test_share_classes_as_members_are_summed(self):
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesOutstanding", None, {
            (CLASS_AXIS, "us-gaap:CommonClassAMember"): 281.0, (CLASS_AXIS, "us-gaap:CommonClassBMember"): 1202.0}))})
        self.assertEqual(values(backup_candidates(tree, FIELD_ROLES[OUTSTANDING], PERIOD_END)), [1483.0])

    def test_one_class_member_alone_is_not_a_sum(self):
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesOutstanding", None, {
            (CLASS_AXIS, "us-gaap:CommonStockMember"): 8100.0}))})
        self.assertEqual(values(backup_candidates(tree, FIELD_ROLES[OUTSTANDING], PERIOD_END)), [])


class DilutedSharesTests(unittest.TestCase):
    def test_the_fiscal_year_count_and_never_a_quarter(self):
        quarter = [fact("us-gaap:WeightedAverageNumberOfDilutedSharesOutstanding", 700.0 * M, "2031-10-01", PERIOD_END)]
        tree = shares_tree(income=[("WeightedAverageNumberOfDilutedSharesOutstanding", 716.4,
                                    {"unit": "xbrli:shares", "decimals": -5})], extra_facts=quarter)
        self.assertEqual(values(candidates(tree, DILUTED, PERIOD_END)), [716.4])
        self.assertEqual(values(candidates(shares_tree(extra_facts=quarter), DILUTED, PERIOD_END)), [])

    def test_the_filers_basic_and_diluted_count(self):
        tree = shares_tree(income=[("WeightedAverageNumberOfShareOutstandingBasicAndDiluted", 512.0,
                                    {"unit": "xbrli:shares"})])
        self.assertEqual(values(candidates(tree, DILUTED, PERIOD_END)), [512.0])

    def test_basic_count_when_basic_and_diluted_earnings_per_share_are_equal(self):
        income = [("WeightedAverageNumberOfSharesOutstandingBasic", 4305.0, {"unit": "xbrli:shares"}),
                  ("EarningsPerShareBasic", 6.70, PER_SHARE), ("EarningsPerShareDiluted", 6.70, PER_SHARE)]
        tree = shares_tree(income=income)
        self.assertEqual(values(candidates(tree, DILUTED, PERIOD_END)), [])
        (derived,) = backup_candidates(tree, FIELD_ROLES[DILUTED], PERIOD_END)
        self.assertEqual((round(derived.value / M, 3), derived.source), (4305.0, Source.DERIVED))

    def test_no_basic_count_for_diluted_when_the_earnings_per_share_differ(self):
        income = [("WeightedAverageNumberOfSharesOutstandingBasic", 4305.0, {"unit": "xbrli:shares"}),
                  ("EarningsPerShareBasic", 6.70, PER_SHARE), ("EarningsPerShareDiluted", 6.65, PER_SHARE)]
        self.assertEqual(backup_candidates(shares_tree(income=income), FIELD_ROLES[DILUTED], PERIOD_END), [])


class ShareMathsTests(unittest.TestCase):
    def _resolved(self, diluted_value, decimals):
        income = [("EarningsPerShareDiluted", 0.14, PER_SHARE),
                  ("WeightedAverageNumberOfDilutedSharesOutstanding", diluted_value,
                   {"unit": "xbrli:shares", "decimals": decimals})]
        tree = shares_tree({"Parenthetical": counts(("CommonStockSharesOutstanding", 710.6))}, income=income)
        return resolve_filing(tree, [PERIOD_END])

    def test_diluted_shares_that_give_back_the_earnings_per_share_hold(self):
        results = self._resolved(716.4, -5)  # 100 / 716.4 = 0.1396 -> 0.14
        self.assertIs(results[(DILUTED, PERIOD_END)].status, Status.PICKED)
        self.assertIn("eps_diluted", results[(DILUTED, PERIOD_END)].reason)
        self.assertIs(results[(OUTSTANDING, PERIOD_END)].status, Status.PICKED)

    def test_an_unscaled_diluted_count_is_a_gap_and_leaves_the_period_end_count_alone(self):
        results = self._resolved(716.4 / M, 1)  # tagged as 716.4 shares
        self.assertIs(results[(DILUTED, PERIOD_END)].status, Status.GAP_MATHS_BROKE)
        self.assertIs(results[(OUTSTANDING, PERIOD_END)].status, Status.PICKED)
        self.assertEqual(round(results[(OUTSTANDING, PERIOD_END)].value / M, 1), 710.6)

    def test_a_derived_count_the_share_band_confirms_is_picked(self):
        notes = {"Parenthetical": counts(("CommonStockSharesIssued", 800.0), ("TreasuryStockCommonShares", 50.0))}
        income = [("WeightedAverageNumberOfDilutedSharesOutstanding", 760.0, {"unit": "xbrli:shares"})]
        result = resolve_filing(shares_tree(notes, income=income), [PERIOD_END], backup_candidates)[(OUTSTANDING, PERIOD_END)]
        self.assertEqual((result.status, round(result.value / M, 3), result.source), (Status.PICKED, 750.0, "derived"))

    def test_a_derived_count_no_check_confirms_is_a_gap(self):
        notes = {"Parenthetical": counts(("CommonStockSharesIssued", 800.0), ("TreasuryStockCommonShares", 50.0))}
        result = resolve_filing(shares_tree(notes), [PERIOD_END], backup_candidates)[(OUTSTANDING, PERIOD_END)]
        self.assertIs(result.status, Status.GAP_BACKUP_NOT_CONFIRMED)


if __name__ == "__main__":
    unittest.main()
