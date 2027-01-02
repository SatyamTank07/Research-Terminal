"""Item 1A context: a filing that provides no risk factors, the prior-year pick, the fallback search, coverage notes,
the legal-proceedings lookup."""

import unittest
from unittest.mock import patch

from app.agents.specialized.risk_analyst.context import (
    coverage_notes,
    locate_item1a,
    locate_legal_proceedings,
    resolve_prior_year,
    retrieve_risk_passages,
    section_not_provided,
)
from tests.risk_analyst.item1a_fixtures import CONCENTRATION, item1a_chunk

LOCATE_PATH = "app.agents.specialized.risk_analyst.context.locate_section_chunks"
SEARCH_PATH = "app.agents.specialized.risk_analyst.context.retrieve_10k_narrative"


class TestSectionNotProvided(unittest.TestCase):
    LONG_BODY = "Our business depends on a small number of suppliers and customers in several regions. " * 6

    def test_not_provided_detection(self):
        self.assertTrue(section_not_provided([item1a_chunk("n", "Not applicable.")]))
        self.assertTrue(section_not_provided([item1a_chunk("n", "As a smaller reporting company, we are not required to provide the information required by this Item.")]))
        self.assertTrue(section_not_provided([]))
        self.assertFalse(section_not_provided([item1a_chunk("r", self.LONG_BODY * 10 + " Not applicable to our Japanese subsidiaries.")]))
        self.assertFalse(section_not_provided([item1a_chunk("r", CONCENTRATION)]))


class TestPriorYear(unittest.TestCase):
    def test_latest_filed_year_before_the_target(self):
        self.assertEqual(resolve_prior_year(2025, [2025, 2023, 2022]), 2023)

    def test_no_earlier_filing_means_no_prior_year(self):
        self.assertIsNone(resolve_prior_year(2025, [2025]))

    def test_unknown_filed_years_assume_the_year_before(self):
        self.assertEqual(resolve_prior_year(2025, None), 2024)


class TestLocateItem1a(unittest.TestCase):
    def test_a_failed_lookup_reads_as_not_found(self):
        with patch(LOCATE_PATH, side_effect=RuntimeError("db down")):
            self.assertEqual(locate_item1a("TEST", 2026), ([], "not_found"))

    def test_asks_for_item_1a(self):
        with patch(LOCATE_PATH, return_value=([], "item_label")) as locate:
            locate_item1a("TEST", 2026)
        locate.assert_called_once_with("TEST", 2026, "Item 1A")


class TestRetrieveRiskPassages(unittest.TestCase):
    def test_one_search_per_risk_vector_each_chunk_once_in_filing_order(self):
        late, early = item1a_chunk("c9", CONCENTRATION, 9), item1a_chunk("c2", CONCENTRATION, 2)
        replies = [[late], RuntimeError("timeout"), [early, late]] + [[]] * 5
        with patch(SEARCH_PATH, side_effect=replies) as search:
            found = retrieve_risk_passages("TEST", 2026)
        self.assertEqual(search.call_count, 8)
        self.assertEqual([c.chunk_id for c in found], ["c2", "c9"])


class TestCoverageNotes(unittest.TestCase):
    def test_full_section_with_a_prior_year_needs_no_note(self):
        self.assertEqual(coverage_notes("TEST", 2026, "full_section", "item_label", 2025, True, "item_3"), [])

    def test_retrieval_fallback_and_missing_prior_year_are_noted_in_order(self):
        notes = coverage_notes("TEST", 2026, "rag_fallback", "not_found", 2025, False, "legal_note")
        self.assertEqual(len(notes), 2)
        self.assertIn("could not be located in the TEST FY2026 10-K", notes[0])
        self.assertIn("Prior-year (FY2025) Item 1A unavailable", notes[1])

    def test_heading_location_note_replaces_the_budget_note(self):
        notes = coverage_notes("TEST", 2026, "budgeted_section", "heading_boundary", None, False, "item_3")
        self.assertEqual(len(notes), 1)
        self.assertIn("section headings", notes[0])

    def test_budgeted_section_is_noted(self):
        notes = coverage_notes("TEST", 2026, "budgeted_section", "item_label", None, False, "item_3")
        self.assertEqual(notes, ["Item 1A exceeded the context budget; non-summary paragraphs were truncated to their lead text."])

    def test_no_legal_source_is_noted_last(self):
        notes = coverage_notes("TEST", 2026, "full_section", "item_label", 2025, False, "none")
        self.assertIn("Prior-year (FY2025)", notes[0])
        self.assertEqual(notes[1], "Neither Item 3 nor a legal-proceedings note was found; litigation risks rest on Item 1A alone.")


class TestLocateLegalProceedings(unittest.TestCase):
    def test_reads_item_3_then_the_statement_notes(self):
        note = item1a_chunk("n1", "A class action lawsuit alleges damages; the court and the plaintiffs " * 4, 9, item="Item 15")
        found = {"Item 3": [], "Item 8": [], "Item 15": [note]}
        with patch(LOCATE_PATH, side_effect=lambda t, fy, item: (found[item], "item_label")) as locate:
            legal = locate_legal_proceedings("TEST", 2026)
        self.assertEqual([c.args[2] for c in locate.call_args_list], ["Item 3", "Item 8", "Item 15"])
        self.assertEqual((legal.source, [c.chunk_id for c in legal.chunks]), ("legal_note", ["n1"]))

    def test_a_failed_lookup_reads_as_none_found(self):
        with patch(LOCATE_PATH, side_effect=RuntimeError("db down")):
            self.assertEqual(locate_legal_proceedings("TEST", 2026).source, "none")


if __name__ == "__main__":
    unittest.main()
