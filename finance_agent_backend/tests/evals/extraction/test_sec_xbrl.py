"""Picking the SEC answer-key fact for a field (evals/extraction/sec_xbrl.py)."""

import unittest

from evals.extraction.field import FieldKind, XbrlField
from evals.extraction.sec_xbrl import annual_fact

FIELD = XbrlField(
    name="revenue",
    kind=FieldKind.PERIOD,
    tags=("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"),
    definition="Total revenue for the fiscal year.",
)
PERIOD_END = "2025-12-31"


def _fact(val, start="2025-01-01", end=PERIOD_END, form="10-K", filed="2026-02-01", accn="0001-26-000001"):
    fact = {"val": val, "end": end, "form": form, "filed": filed, "accn": accn}
    if start is not None:
        fact["start"] = start
    return fact


def _us_gaap(**facts_by_tag):
    return {tag: {"units": {"USD": facts}} for tag, facts in facts_by_tag.items()}


class AnnualFactTests(unittest.TestCase):
    def test_reads_the_annual_10k_fact_in_millions(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[_fact(94_827_000_000)])

        fact = annual_fact(us_gaap, FIELD, PERIOD_END)

        self.assertEqual(fact["value"], 94_827.0)
        self.assertEqual(fact["tag"], "RevenueFromContractWithCustomerExcludingAssessedTax")
        self.assertEqual(fact["accession"], "0001-26-000001")

    def test_skips_quarterly_10q_other_year_and_balance_sheet_facts(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[
            _fact(1, start="2025-10-01"),               # a fourth quarter, about 90 days
            _fact(2, form="10-Q"),                      # a quarterly report, not the annual one
            _fact(3, start="2024-01-01", end="2024-12-31"),  # the prior fiscal year
            _fact(4, start=None),                       # a point-in-time fact has no start date
            _fact(94_827_000_000),
        ])

        self.assertEqual(annual_fact(us_gaap, FIELD, PERIOD_END)["value"], 94_827.0)

    def test_accepts_a_53_week_fiscal_year(self):
        us_gaap = _us_gaap(Revenues=[_fact(215_938_000_000, start="2025-01-27", end="2026-01-25")])

        self.assertEqual(annual_fact(us_gaap, FIELD, "2026-01-25")["value"], 215_938.0)

    def test_the_latest_filing_wins_when_a_later_10k_restates_the_year(self):
        us_gaap = _us_gaap(RevenueFromContractWithCustomerExcludingAssessedTax=[
            _fact(100_000_000, filed="2027-02-01", accn="later"),
            _fact(90_000_000, filed="2026-02-01", accn="original"),
        ])

        fact = annual_fact(us_gaap, FIELD, PERIOD_END)

        self.assertEqual((fact["value"], fact["accession"]), (100.0, "later"))

    def test_the_first_tag_with_a_fact_wins(self):
        us_gaap = _us_gaap(
            RevenueFromContractWithCustomerExcludingAssessedTax=[_fact(1_000_000)],
            Revenues=[_fact(2_000_000)],
        )

        self.assertEqual(annual_fact(us_gaap, FIELD, PERIOD_END)["tag"], "RevenueFromContractWithCustomerExcludingAssessedTax")

    def test_falls_back_to_a_later_tag_when_the_first_has_no_fact(self):
        us_gaap = _us_gaap(Revenues=[_fact(215_938_000_000)])

        self.assertEqual(annual_fact(us_gaap, FIELD, PERIOD_END)["tag"], "Revenues")

    def test_no_fact_under_any_tag_is_none(self):
        us_gaap = _us_gaap(Revenues=[_fact(1, form="10-Q")])

        self.assertIsNone(annual_fact(us_gaap, FIELD, PERIOD_END))
