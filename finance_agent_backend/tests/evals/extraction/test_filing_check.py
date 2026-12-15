"""One filing graded against its reviewed key slice (evals/extraction/filing_check.py) and the report of where the key
and the SEC tag recipes differ (evals/extraction/key_drift.py)."""

import unittest
from unittest.mock import patch

from evals.extraction import filing_check
from evals.extraction.compare import Band
from evals.extraction.filing_check import GROUPS, IngestedFiling
from evals.extraction.key_drift import key_drift
from evals.extraction.key_slice import KeyCell

FIELDS = [field.name for fields in GROUPS.values() for field in fields]
ACCESSION = "0000104169-25-000021"
NET_SALES_TAG = "RevenueFromContractWithCustomerExcludingAssessedTax"
NET_SALES, TOTAL_REVENUES = 642_637.0, 648_125.0


def cells(**overrides) -> dict:
    out = {name: KeyCell(name, 100.0, "agreed", "tag") for name in FIELDS}
    out.update(overrides)
    return out


def checked(key: dict, ours: dict):
    extraction = type("Extraction", (), {"annual": {2024: ours}, "balance": {2024: {}}})()
    with patch.object(filing_check, "our_extraction", return_value=extraction), \
            patch.object(filing_check, "diagnose", return_value=()):
        return {c.field.name: c for c in filing_check.check_filing(IngestedFiling("WMT", 2024, "2024-01-31", ()), key,
                                                                    "answer key")}


class CheckFilingTests(unittest.TestCase):
    def test_a_decided_cell_is_graded_against_its_value(self):
        key = cells(revenue=KeyCell("revenue", TOTAL_REVENUES, "decided", "printed", "Total revenues", "caption 1"))

        result = checked(key, {"revenue": TOTAL_REVENUES})["revenue"]

        self.assertIs(result.result.band, Band.PASS)
        self.assertEqual((result.key, result.answer.note), (TOTAL_REVENUES, "answer key"))

    def test_unclear_and_not_in_filing_cells_are_left_out_and_others_graded(self):
        key = cells(revenue=KeyCell("revenue", None, "unclear", reason="two readings fit"),
                    operating_income=KeyCell("operating_income", None, "not_in_filing"))

        results = checked(key, {"revenue": 5.0, "operating_income": 5.0, "pretax_income": 120.0})

        self.assertIs(results["revenue"].result.band, Band.UNCLEAR)
        self.assertIs(results["operating_income"].result.band, Band.NO_KEY)
        self.assertIs(results["pretax_income"].result.band, Band.CRITICAL)  # 20% off the key


def us_gaap():
    def fact(value):
        return {"units": {"USD": [{"start": "2023-02-01", "end": "2024-01-31", "val": value * 1_000_000, "form": "10-K",
                                    "accn": ACCESSION, "filed": "2024-03-15"}]}}
    return {NET_SALES_TAG: fact(NET_SALES), "OperatingIncomeLoss": fact(27_012.0)}


class KeyDriftTests(unittest.TestCase):
    def test_only_cells_where_the_key_and_the_recipe_differ_are_listed(self):
        key = {name: KeyCell(name, None, "not_in_filing") for name in FIELDS}
        key["revenue"] = KeyCell("revenue", TOTAL_REVENUES, "decided", "printed", "Total revenues", "caption 1")
        key["operating_income"] = KeyCell("operating_income", 27_012.0, "agreed", "tag")
        key["net_income"] = KeyCell("net_income", 15_511.0, "decided", "printed", "Consolidated net income", "no tag")

        drifts = {d.field: d for d in key_drift(key, us_gaap(), "2024-01-31")}

        self.assertEqual(set(drifts), {"revenue", "net_income"})
        self.assertEqual((drifts["revenue"].key_value, drifts["revenue"].recipe_value), (TOTAL_REVENUES, NET_SALES))
        self.assertEqual(drifts["revenue"].reason, "caption 1")
        self.assertIsNone(drifts["net_income"].recipe_value)


if __name__ == "__main__":
    unittest.main()
