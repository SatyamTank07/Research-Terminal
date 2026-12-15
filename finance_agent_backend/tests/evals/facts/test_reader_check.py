"""The fact reader's check against SEC companyfacts (evals/facts/reader_check.py)."""

import unittest

from app.services.ingestion.ixbrl_facts import Context, Fact, FilingFacts
from evals.facts.reader_check import compare, our_keys, sec_keys, sec_unit


def _fact(concept, context_id, value, unit_id="usd", decimals=-6):
    return Fact(concept=concept, context_id=context_id, unit_id=unit_id, value=value, text="", decimals=decimals,
                scale=6, negated=False, fact_format="", fact_id="", hidden=False, table_index=None, row_label="")


FILING = FilingFacts(
    contexts={"d": Context("d", "2025-01-01", "2025-12-31"), "i": Context("i", None, "2025-12-31"),
              "seg": Context("seg", "2025-01-01", "2025-12-31", {"srt:ProductOrServiceAxis": "x:Member"})},
    units={"usd": "iso4217:USD", "seg": "utr:Segment", "eps": "iso4217:USD/xbrli:shares"},
    facts=[
        _fact("us-gaap:Revenues", "d", 100e6),
        _fact("us-gaap:Revenues", "seg", 60e6),  # dimensioned: SEC companyfacts never lists it
        _fact("us-gaap:Assets", "i", 500e6),
        _fact("us-gaap:Assets", "i", 500.4e6, decimals=-8),  # the same figure, rounded in the text
        _fact("us-gaap:NumberOfReportableSegments", "d", 3, unit_id="seg", decimals=None),
        _fact("aapl:Custom", "d", 7e6),  # an extension concept: not in us-gaap companyfacts
    ],
)

SEC = {
    "Revenues": {"units": {"USD": [{"start": "2025-01-01", "end": "2025-12-31", "val": 100e6, "accn": "A"},
                                   {"start": "2024-01-01", "end": "2024-12-31", "val": 90e6, "accn": "B"}]}},
    "Assets": {"units": {"USD": [{"end": "2025-12-31", "val": 500e6, "accn": "A"}]}},
    "NumberOfReportableSegments": {"units": {"Segment": [{"start": "2025-01-01", "end": "2025-12-31", "val": 3,
                                                          "accn": "A"}]}},
}


class UnitTests(unittest.TestCase):
    def test_sec_names_each_measure_without_its_prefix(self):
        self.assertEqual(sec_unit("iso4217:USD/xbrli:shares"), "USD/shares")
        self.assertEqual(sec_unit("utr:Segment"), "Segment")


class CompareTests(unittest.TestCase):
    def test_every_sec_fact_of_the_accession_is_found_and_ours_are_listed(self):
        check = compare(our_keys(FILING), sec_keys(SEC, "A"))
        self.assertEqual((check.sec_found, check.sec_facts), (3, 3))
        self.assertEqual((check.ours_listed, check.ours), (4, 4))  # the rounded copy counts as listed
        self.assertFalse(check.misses)

    def test_a_value_that_differs_and_a_fact_not_read_are_misses(self):
        sec = {"Revenues": {"units": {"USD": [{"start": "2025-01-01", "end": "2025-12-31", "val": 101e6, "accn": "A"}]}},
               "Liabilities": {"units": {"USD": [{"end": "2025-12-31", "val": 1e6, "accn": "A"}]}}}
        check = compare(our_keys(FILING), sec_keys(sec, "A"))
        self.assertEqual(check.misses["value differs"], 1)
        self.assertEqual(check.misses["SEC fact not read"], 1)
        self.assertEqual(check.sec_found, 0)

    def test_dimensioned_and_extension_facts_are_left_out(self):
        concepts = {key[0] for key in our_keys(FILING)}
        self.assertEqual(concepts, {"Revenues", "Assets", "NumberOfReportableSegments"})
        self.assertEqual(len(our_keys(FILING)[("Revenues", "2025-01-01", "2025-12-31", "USD")]), 1)


    def test_a_zero_length_period_matches_sec_listing_it_as_an_instant(self):
        filing = FilingFacts(contexts={"z": Context("z", "2025-05-01", "2025-05-01")}, units={"usd": "iso4217:USD"},
                             facts=[_fact("us-gaap:GoodwillImpairmentLoss", "z", 0.0)])
        sec = {"GoodwillImpairmentLoss": {"units": {"USD": [{"end": "2025-05-01", "val": 0, "accn": "A"}]}}}
        check = compare(our_keys(filing), sec_keys(sec, "A"))
        self.assertEqual((check.sec_found, check.ours_listed), (1, 1))


if __name__ == "__main__":
    unittest.main()
