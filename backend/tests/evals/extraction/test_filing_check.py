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


class ExtractorChoiceTests(unittest.TestCase):
    def test_names_is_the_default_and_tagged_reads_the_tagged_extractor(self):
        names = type("Extraction", (), {"annual": {2024: {"revenue": 1.0}}, "balance": {2024: {}}})()
        tagged = type("Extraction", (), {"annual": {2024: {"revenue": 2.0}}, "balance": {2024: {}}})()
        filing = IngestedFiling("WMT", 2024, "2024-01-31", ())
        filing_check.our_extraction.cache_clear()
        self.addCleanup(filing_check.our_extraction.cache_clear)
        with patch.object(filing_check, "names_extraction", return_value=names), \
                patch.object(filing_check, "extract_tagged", return_value=tagged) as tagged_call, \
                patch.object(filing_check, "diagnose", return_value=()):
            default = {c.field.name: c.ours for c in filing_check.check_filing(filing, cells(), "answer key")}
            chosen = {c.field.name: c.ours for c in filing_check.check_filing(filing, cells(), "answer key",
                                                                               extractor="tagged")}
        self.assertEqual((default["revenue"], chosen["revenue"]), (1.0, 2.0))
        tagged_call.assert_called_with("WMT", 2024)

    def test_a_tagged_gap_is_never_read_as_zero(self):
        gap = {"FY2024.noncontrolling_interests": {"status": "gap: maths broke"}}
        tagged = type("Extraction", (), {"annual": {2024: {}}, "balance": {2024: {}}, "field_provenance": gap})()
        filing = IngestedFiling("WMT", 2024, "2024-01-31", ())
        with patch.object(filing_check, "our_extraction", return_value=tagged), \
                patch.object(filing_check, "diagnose", return_value=()):
            results = {c.field.name: c for c in filing_check.check_filing(filing, cells(), "answer key", "tagged")}
        self.assertIsNone(results["noncontrolling_interests"].ours)
        self.assertEqual(results["noncontrolling_interests"].status, "gap: maths broke")
        self.assertIsNone(results["revenue"].ours)  # no status at all: not extracted

    def grade_debt(self, provenance, balance):
        tagged = type("Extraction", (), {"annual": {2024: {}}, "balance": {2024: balance},
                                         "field_provenance": provenance})()
        filing = IngestedFiling("WMT", 2024, "2024-01-31", ())
        with patch.object(filing_check, "our_extraction", return_value=tagged), \
                patch.object(filing_check, "diagnose", return_value=()):
            return {c.field.name: c for c in filing_check.check_filing(filing, cells(), "answer key", "tagged")}

    def test_a_sum_with_a_withheld_part_is_a_gap_not_the_parts_found(self):
        provenance = {"FY2024.short_term_debt": {"status": "gap: low confidence"},
                      "FY2024.long_term_debt": {"status": "picked"}}
        results = self.grade_debt(provenance, {"long_term_debt": 36000.0})
        self.assertIsNone(results["total_debt"].ours)

    def test_a_sum_read_without_its_split_is_graded(self):
        gap = {"status": "gap: ambiguous"}
        provenance = {"FY2024.short_term_debt": gap, "FY2024.long_term_debt": gap}
        result = self.grade_debt(provenance, {"total_debt": 100.0})["total_debt"]
        self.assertEqual((result.ours, result.result.band, result.status), (100.0, Band.PASS, "picked"))

    def test_a_sum_with_a_part_not_reported_adds_the_rest(self):
        provenance = {"FY2024.short_term_debt": {"status": "not reported"},
                      "FY2024.long_term_debt": {"status": "picked"}}
        results = self.grade_debt(provenance, {"short_term_debt": 0.0, "long_term_debt": 36000.0})
        self.assertEqual(results["total_debt"].ours, 36000.0)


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
