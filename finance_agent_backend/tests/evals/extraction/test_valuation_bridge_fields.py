"""The valuation-bridge answer keys and our side of them (evals/extraction/valuation_bridge/fields.py)."""

import unittest

from evals.extraction.field import SecFact
from evals.extraction.sec_xbrl import sec_answer
from evals.extraction.valuation_bridge.fields import (
    CASH_AND_EQUIVALENTS,
    MARKETABLE_SECURITIES,
    NONCONTROLLING_INTERESTS,
    PERIOD_END_SHARES_OUTSTANDING,
    TOTAL_DEBT,
    WEIGHTED_DILUTED_SHARES,
)


def _lookup(**values_by_tag):
    def fact(tag):
        value = values_by_tag.get(tag)
        return None if value is None else SecFact(tag=tag, value=value, accession="a", filed="2026-02-01")
    return fact


def _terms(answer):
    return [(sign, fact.tag) for sign, fact in answer.terms]


class TotalDebtAnswerKeyTests(unittest.TestCase):
    def test_current_pieces_plus_the_noncurrent_part(self):
        # AAPL FY2025: commercial paper + current term debt + non-current term debt.
        answer = TOTAL_DEBT.recipe(_lookup(
            CommercialPaper=7_979.0, LongTermDebtCurrent=12_350.0, LongTermDebtNoncurrent=78_328.0, LongTermDebt=90_678.0,
        ))

        self.assertAlmostEqual(answer.value, 98_657.0)
        self.assertEqual(_terms(answer), [(1, "CommercialPaper"), (1, "LongTermDebtCurrent"), (1, "LongTermDebtNoncurrent")])

    def test_debt_current_replaces_the_current_pieces(self):
        # NVDA FY2026 files both DebtCurrent and LongTermDebtCurrent for the same 999.
        answer = TOTAL_DEBT.recipe(_lookup(DebtCurrent=999.0, LongTermDebtCurrent=999.0, LongTermDebtNoncurrent=7_469.0))

        self.assertAlmostEqual(answer.value, 8_468.0)
        self.assertEqual(_terms(answer), [(1, "DebtCurrent"), (1, "LongTermDebtNoncurrent")])

    def test_long_term_debt_alone_is_the_later_part(self):
        # TSLA FY2025 tags only the part due later as LongTermDebt.
        answer = TOTAL_DEBT.recipe(_lookup(DebtCurrent=1_569.0, LongTermDebt=6_584.0))

        self.assertAlmostEqual(answer.value, 8_153.0)

    def test_long_term_debt_loses_its_current_part_when_that_is_tagged_too(self):
        answer = TOTAL_DEBT.recipe(_lookup(CommercialPaper=7_979.0, LongTermDebtCurrent=12_350.0, LongTermDebt=90_678.0))

        self.assertAlmostEqual(answer.value, 7_979.0 + 90_678.0)
        self.assertEqual(_terms(answer), [
            (1, "CommercialPaper"), (1, "LongTermDebtCurrent"), (1, "LongTermDebt"), (-1, "LongTermDebtCurrent"),
        ])

    def test_one_current_amount_filed_under_two_tags_counts_once(self):
        # A filer tags the same 874 as short-term borrowings and as the current part of long-term debt.
        answer = TOTAL_DEBT.recipe(_lookup(ShortTermBorrowings=874.0, LongTermDebtCurrent=874.0, LongTermDebtNoncurrent=2_348.0))

        self.assertAlmostEqual(answer.value, 3_222.0)

    def test_long_term_debt_filed_with_its_finance_leases_loses_the_lease_part(self):
        answer = TOTAL_DEBT.recipe(_lookup(
            CommercialPaper=1_495.0, LongTermDebtAndCapitalLeaseObligations=42_119.0, FinanceLeaseLiabilityNoncurrent=119.0,
        ))

        self.assertAlmostEqual(answer.value, 1_495.0 + 42_000.0)

    def test_current_pieces_filed_under_their_other_names(self):
        answer = TOTAL_DEBT.recipe(_lookup(
            CommercialPaper=1_495.0, OtherShortTermBorrowings=56.0, LongTermDebtAndCapitalLeaseObligationsCurrent=1_822.0,
            LongTermDebtAndCapitalLeaseObligations=42_119.0,
        ))

        self.assertAlmostEqual(answer.value, 1_495.0 + 56.0 + 1_822.0 + 42_119.0)

    def test_long_term_debt_loses_its_current_part_under_whichever_tag_it_was_filed(self):
        answer = TOTAL_DEBT.recipe(_lookup(
            ShortTermBorrowings=2_085.0, LongTermDebtAndCapitalLeaseObligationsCurrent=1_796.0, LongTermDebt=18_358.0,
        ))

        self.assertAlmostEqual(answer.value, 2_085.0 + 18_358.0)

    def test_long_term_notes_payable_when_nothing_else_is_filed(self):
        answer = TOTAL_DEBT.recipe(_lookup(DebtCurrent=7_199.0, LongTermNotesPayable=122_342.0))

        self.assertAlmostEqual(answer.value, 129_541.0)

    def test_finance_leases_are_not_debt(self):
        answer = TOTAL_DEBT.recipe(_lookup(DebtCurrent=1_569.0, LongTermDebt=6_584.0, FinanceLeaseLiability=223.0))

        self.assertAlmostEqual(answer.value, 8_153.0)

    def test_no_debt_tag_is_no_answer(self):
        self.assertIsNone(TOTAL_DEBT.recipe(_lookup(FinanceLeaseLiability=223.0)))


class OurTotalDebtTests(unittest.TestCase):
    def test_ours_adds_short_and_long_term_debt(self):
        self.assertEqual(TOTAL_DEBT.our_value({"short_term_debt": 20_329.0, "long_term_debt": 78_328.0}), 98_657.0)

    def test_a_zero_part_still_counts(self):
        self.assertEqual(TOTAL_DEBT.our_value({"short_term_debt": 0, "long_term_debt": 65_648.0}), 65_648.0)

    def test_nothing_extracted_is_none(self):
        self.assertIsNone(TOTAL_DEBT.our_value({"revenue": 1.0}))


class CashAnswerKeyTests(unittest.TestCase):
    def test_reads_the_balance_sheet_cash_line_and_leaves_restricted_cash_out(self):
        us_gaap = {
            tag: {"units": {"USD": [{"val": val, "end": "2025-12-31", "form": "10-K", "filed": "2026-02-06", "accn": "a"}]}}
            for tag, val in [
                ("CashAndCashEquivalentsAtCarryingValue", 86_810_000_000),
                ("RestrictedCashNoncurrent", 2_996_000_000),
                ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", 90_106_000_000),
            ]
        }

        answer = sec_answer(us_gaap, CASH_AND_EQUIVALENTS, "2025-12-31")

        self.assertEqual(answer.value, 86_810.0)
        self.assertEqual([fact.tag for _, fact in answer.terms], ["CashAndCashEquivalentsAtCarryingValue"])

    def test_ours_is_the_extracted_cash_and_equivalents(self):
        self.assertEqual(CASH_AND_EQUIVALENTS.our_value({"cash_and_equivalents": 16_513.0}), 16_513.0)


class MarketableSecuritiesAnswerKeyTests(unittest.TestCase):
    def test_current_plus_non_current(self):
        # AAPL FY2025.
        answer = MARKETABLE_SECURITIES.recipe(_lookup(MarketableSecuritiesCurrent=18_763.0, MarketableSecuritiesNoncurrent=77_723.0))

        self.assertAlmostEqual(answer.value, 96_486.0)

    def test_short_term_investments_stand_in_for_the_current_part(self):
        # TSLA FY2025.
        answer = MARKETABLE_SECURITIES.recipe(_lookup(ShortTermInvestments=27_546.0))

        self.assertEqual(_terms(answer), [(1, "ShortTermInvestments")])

    def test_the_first_current_tag_wins(self):
        answer = MARKETABLE_SECURITIES.recipe(_lookup(MarketableSecuritiesCurrent=36_219.0, ShortTermInvestments=1.0))

        self.assertAlmostEqual(answer.value, 36_219.0)

    def test_the_available_for_sale_total_and_strategic_stakes_are_not_used(self):
        # AMZN FY2025: the AFS total (45,800) also holds securities counted in cash equivalents.
        answer = MARKETABLE_SECURITIES.recipe(_lookup(
            MarketableSecuritiesCurrent=36_219.0, AvailableForSaleSecuritiesDebtSecurities=45_800.0, LongTermInvestments=9_000.0,
        ))

        self.assertAlmostEqual(answer.value, 36_219.0)

    def test_no_securities_tag_is_no_answer(self):
        # NVDA FY2026 files only the AFS total.
        self.assertIsNone(MARKETABLE_SECURITIES.recipe(_lookup(AvailableForSaleSecuritiesDebtSecurities=39_520.0)))


class NoncontrollingInterestsAnswerKeyTests(unittest.TestCase):
    def test_equity_and_redeemable_interests_add_up(self):
        # TSLA FY2025: 670 in equity + 58 redeemable (mezzanine).
        answer = NONCONTROLLING_INTERESTS.recipe(_lookup(
            MinorityInterest=670.0, RedeemableNoncontrollingInterestEquityCarryingAmount=58.0,
            StockholdersEquity=82_137.0, StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=82_807.0,
        ))

        self.assertAlmostEqual(answer.value, 728.0)
        self.assertEqual(_terms(answer), [(1, "MinorityInterest"), (1, "RedeemableNoncontrollingInterestEquityCarryingAmount")])

    def test_a_filer_tagging_equity_but_no_outside_owners_has_zero(self):
        # AAPL FY2025.
        answer = NONCONTROLLING_INTERESTS.recipe(_lookup(StockholdersEquity=73_733.0))

        self.assertEqual((answer.value, answer.terms), (0.0, ()))
        self.assertIn("no noncontrolling-interest tag", answer.note)

    def test_an_equity_total_that_differs_without_an_nci_tag_is_no_answer(self):
        # Outside owners exist (the two equity totals differ) but under a tag we do not read.
        answer = NONCONTROLLING_INTERESTS.recipe(_lookup(
            StockholdersEquity=100.0, StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=110.0,
        ))

        self.assertIsNone(answer)

    def test_no_equity_tag_is_no_answer(self):
        self.assertIsNone(NONCONTROLLING_INTERESTS.recipe(_lookup()))


class OurNoncontrollingInterestsTests(unittest.TestCase):
    def test_no_extracted_line_means_zero(self):
        self.assertEqual(NONCONTROLLING_INTERESTS.our_value({"stockholders_equity": 73_733.0}), 0.0)

    def test_an_extracted_line_is_read_as_is(self):
        self.assertEqual(NONCONTROLLING_INTERESTS.our_value({"noncontrolling_interests": 728.0}), 728.0)


class ShareCountFieldTests(unittest.TestCase):
    def test_share_counts_are_filed_in_shares(self):
        self.assertEqual((WEIGHTED_DILUTED_SHARES.unit, PERIOD_END_SHARES_OUTSTANDING.unit), ("shares", "shares"))

    def test_weighted_diluted_is_a_year_average_and_period_end_a_year_end_balance(self):
        us_gaap = {
            "WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": [
                {"val": 3_528_000_000, "start": "2025-01-01", "end": "2025-12-31", "form": "10-K", "filed": "2026-01-29", "accn": "a"},
            ]}},
            "CommonStockSharesOutstanding": {"units": {"shares": [
                {"val": 3_751_000_000, "end": "2025-12-31", "form": "10-K", "filed": "2026-01-29", "accn": "a"},
            ]}},
        }

        self.assertAlmostEqual(sec_answer(us_gaap, WEIGHTED_DILUTED_SHARES, "2025-12-31").value, 3_528.0)
        self.assertAlmostEqual(sec_answer(us_gaap, PERIOD_END_SHARES_OUTSTANDING, "2025-12-31").value, 3_751.0)
