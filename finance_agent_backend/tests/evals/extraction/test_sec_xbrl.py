"""Picking the SEC answer-key facts for a field (evals/extraction/sec_xbrl.py)."""

import unittest

from evals.extraction.field import FieldKind, SecAnswer, XbrlField
from evals.extraction.sec_xbrl import original_filing, sec_answer

FIELD = XbrlField(
    name="revenue",
    kind=FieldKind.PERIOD,
    tags=("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"),
    definition="Total revenue for the fiscal year.",
)
BALANCE = XbrlField(name="cash", kind=FieldKind.POINT_IN_TIME, tags=("Cash",), definition="Cash at the year-end.")
PERIOD_END = "2025-12-31"


def _fact(val, start="2025-01-01", end=PERIOD_END, form="10-K", filed="2026-02-01", accn="0001-26-000001"):
    fact = {"val": val, "end": end, "form": form, "filed": filed, "accn": accn}
    if start is not None:
        fact["start"] = start
    return fact


def _us_gaap(**facts_by_tag):
    return {tag: {"units": {"USD": facts}} for tag, facts in facts_by_tag.items()}


def _tag(answer):
    return answer.terms[0][1].tag


class PeriodFactTests(unittest.TestCase):
    def test_reads_the_annual_10k_fact_in_millions(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[_fact(94_827_000_000)])

        answer = sec_answer(us_gaap, FIELD, PERIOD_END)

        self.assertEqual(answer.value, 94_827.0)
        (sign, fact), = answer.terms
        self.assertEqual((sign, fact.tag, fact.accession), (1, "RevenueFromContractWithCustomerExcludingAssessedTax", "0001-26-000001"))

    def test_skips_quarterly_10q_other_year_and_balance_sheet_facts(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[
            _fact(1, start="2025-10-01"),                    # a fourth quarter, about 90 days
            _fact(2, form="10-Q"),                           # a quarterly report, not the annual one
            _fact(3, start="2024-01-01", end="2024-12-31"),  # the prior fiscal year
            _fact(4, start=None),                            # a point-in-time fact has no start date
            _fact(94_827_000_000),
        ])

        self.assertEqual(sec_answer(us_gaap, FIELD, PERIOD_END).value, 94_827.0)

    def test_accepts_a_53_week_fiscal_year(self):
        us_gaap = _us_gaap(Revenues=[_fact(215_938_000_000, start="2025-01-27", end="2026-01-25")])

        self.assertEqual(sec_answer(us_gaap, FIELD, "2026-01-25").value, 215_938.0)

    def test_the_original_filing_wins_when_a_later_10k_restates_the_year(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[
            _fact(100_000_000, filed="2027-02-01", accn="later"),
            _fact(90_000_000, filed="2026-02-01", accn="original"),
        ])

        answer = sec_answer(us_gaap, FIELD, PERIOD_END)

        self.assertEqual((answer.value, answer.terms[0][1].accession), (90.0, "original"))

    def test_a_given_filing_is_read_instead(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[
            _fact(100_000_000, filed="2027-02-01", accn="later"),
            _fact(90_000_000, filed="2026-02-01", accn="original"),
        ])

        self.assertEqual(sec_answer(us_gaap, FIELD, PERIOD_END, accession="later").value, 100.0)

    def test_the_first_tag_with_a_fact_wins(self):
        us_gaap = _us_gaap(
            RevenueFromContractWithCustomerExcludingAssessedTax=[_fact(1_000_000)],
            Revenues=[_fact(2_000_000)],
        )

        self.assertEqual(_tag(sec_answer(us_gaap, FIELD, PERIOD_END)), "RevenueFromContractWithCustomerExcludingAssessedTax")

    def test_falls_back_to_a_later_tag_when_the_first_has_no_fact(self):
        us_gaap = _us_gaap(Revenues=[_fact(215_938_000_000)])

        self.assertEqual(_tag(sec_answer(us_gaap, FIELD, PERIOD_END)), "Revenues")

    def test_no_fact_under_any_tag_is_none(self):
        us_gaap = _us_gaap(Revenues=[_fact(1, form="10-Q")])

        self.assertIsNone(sec_answer(us_gaap, FIELD, PERIOD_END))


class PointInTimeFactTests(unittest.TestCase):
    def test_reads_the_balance_on_the_year_end_date(self):
        us_gaap = _us_gaap(Cash=[
            _fact(1, start="2025-01-01"),            # a year-long flow is not a balance
            _fact(2, start=None, end="2024-12-31"),  # the prior year-end
            _fact(3, start=None, form="10-Q"),
            _fact(16_139_000_000, start=None),
        ])

        self.assertEqual(sec_answer(us_gaap, BALANCE, PERIOD_END).value, 16_139.0)

    def test_the_original_filing_wins_for_a_balance_too(self):
        us_gaap = _us_gaap(Cash=[
            _fact(5_000_000, start=None, filed="2026-02-01", accn="original"),
            _fact(6_000_000, start=None, filed="2027-02-01", accn="later"),
        ])

        self.assertEqual(sec_answer(us_gaap, BALANCE, PERIOD_END).value, 5.0)


class RecipeTests(unittest.TestCase):
    def test_a_recipe_builds_the_answer_from_facts_of_the_field_kind(self):
        def double_cash(fact):
            found = fact("Cash")
            return None if found is None else SecAnswer(value=2 * found.value, terms=((1, found), (1, found)))

        field = XbrlField(name="x", kind=FieldKind.POINT_IN_TIME, definition="d", recipe=double_cash)
        us_gaap = _us_gaap(Cash=[_fact(1_000_000, start="2025-01-01"), _fact(3_000_000, start=None)])

        self.assertEqual(sec_answer(us_gaap, field, PERIOD_END).value, 6.0)


class OriginalFilingTests(unittest.TestCase):
    def test_the_first_10k_filed_for_the_year_end_is_the_original(self):
        us_gaap = _us_gaap(
            Revenues=[_fact(1, filed="2027-02-01", accn="later"), _fact(1, filed="2026-02-01", accn="original")],
            Cash=[_fact(1, start=None, form="10-Q", filed="2025-11-01", accn="quarterly")],
        )

        self.assertEqual(original_filing(us_gaap, PERIOD_END), "original")

    def test_an_amendment_filed_later_does_not_replace_the_original(self):
        us_gaap = _us_gaap(Revenues=[_fact(1, form="10-K/A", filed="2026-06-01", accn="amendment"), _fact(1)])

        self.assertEqual(original_filing(us_gaap, PERIOD_END), "0001-26-000001")

    def test_a_tag_only_a_later_10k_files_for_the_year_is_not_mixed_in(self):
        # The original 10-K tagged revenue only; the next 10-K added a tag for the same year as a comparative.
        field = XbrlField(name="x", kind=FieldKind.PERIOD, tags=("Narrow", "Revenues"), definition="d")
        us_gaap = _us_gaap(
            Revenues=[_fact(90_000_000, accn="original")],
            Narrow=[_fact(80_000_000, filed="2027-02-01", accn="later")],
        )

        answer = sec_answer(us_gaap, field, PERIOD_END)

        self.assertEqual((_tag(answer), answer.value), ("Revenues", 90.0))

    def test_no_10k_for_the_year_end_is_none(self):
        self.assertIsNone(original_filing(_us_gaap(Revenues=[_fact(1, form="10-Q")]), PERIOD_END))


class UnitTests(unittest.TestCase):
    def test_a_share_count_is_read_from_the_shares_unit_in_millions(self):
        field = XbrlField(name="shares", kind=FieldKind.PERIOD, unit="shares", tags=("Diluted",), definition="d")
        us_gaap = {"Diluted": {"units": {"shares": [_fact(15_004_697_000)], "USD": [_fact(1)]}}}

        self.assertAlmostEqual(sec_answer(us_gaap, field, PERIOD_END).value, 15_004.697)

    def test_a_dollar_field_ignores_other_units(self):
        us_gaap = {"Revenues": {"units": {"shares": [_fact(5_000_000)]}}}

        self.assertIsNone(sec_answer(us_gaap, FIELD, PERIOD_END))
