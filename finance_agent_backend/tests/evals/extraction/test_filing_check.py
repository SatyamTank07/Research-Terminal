"""One field graded against the SEC answer key, with the accepted differences applied (evals/extraction/filing_check.py)."""

import unittest
from unittest.mock import patch

from evals.extraction import accepted
from evals.extraction.accepted import Accepted
from evals.extraction.compare import Band
from evals.extraction.field import FieldKind, SecAnswer, SecFact, XbrlField
from evals.extraction.filing_check import grade_field

NET_SALES_TAG = "RevenueFromContractWithCustomerExcludingAssessedTax"
REVENUE = XbrlField("revenue", FieldKind.PERIOD, "Total revenue.", tags=(NET_SALES_TAG,))
ACCESSION = "0000104169-25-000021"
NET_SALES, TOTAL_REVENUES = 642_637.0, 648_125.0


def us_gaap():
    def fact(value):
        return {"units": {"USD": [{"start": "2023-02-01", "end": "2024-01-31", "val": value * 1_000_000, "form": "10-K",
                                    "accn": ACCESSION, "filed": "2025-03-14"}]}}
    return {"Revenues": fact(TOTAL_REVENUES), NET_SALES_TAG: fact(NET_SALES)}


def grade(ours, entries):
    key = SecAnswer(NET_SALES, ((1, SecFact(NET_SALES_TAG, NET_SALES, ACCESSION, None)),))
    with patch.dict(accepted.ACCEPTED, entries, clear=True):
        return grade_field(REVENUE, ours, key, "WMT", 2024, us_gaap(), "2024-01-31", ACCESSION)


WMT = {("WMT", None, "revenue"): Accepted("total revenues hold other income", tags=("Revenues",))}


class GradeFieldTests(unittest.TestCase):
    def test_a_value_on_the_alternative_tag_is_accepted(self):
        result = grade(TOTAL_REVENUES, WMT)

        self.assertIs(result.band, Band.ACCEPTED)
        self.assertEqual(result.reason, "total revenues hold other income")

    def test_a_value_far_from_the_alternative_is_graded_normally(self):
        self.assertIs(grade(500_000.0, WMT).band, Band.CRITICAL)  # cost of sales read as revenue

    def test_a_value_on_the_key_stays_a_pass(self):
        self.assertIs(grade(NET_SALES, WMT).band, Band.PASS)

    def test_a_case_nobody_listed_is_graded_normally(self):
        self.assertIs(grade(TOTAL_REVENUES, {}).band, Band.MINOR)

    def test_a_gap_entry_accepts_the_reviewed_gap_only(self):
        entries = {("WMT", 2024, "revenue"): Accepted("reviewed gap", gap_pct=0.85, tolerance_pp=0.5)}

        self.assertIs(grade(TOTAL_REVENUES, entries).band, Band.ACCEPTED)
        self.assertIs(grade(TOTAL_REVENUES * 1.05, entries).band, Band.MAJOR)


if __name__ == "__main__":
    unittest.main()
