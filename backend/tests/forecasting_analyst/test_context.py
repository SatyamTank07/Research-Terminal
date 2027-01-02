"""Tests for the forecast context: locating Item 7, the outlook-search fallback, excerpt rendering and
coverage warnings (database and retrieval mocked)."""

import unittest
from unittest.mock import patch

from app.agents.specialized.forecasting_analyst.context import (
    BUDGETED_SECTION_WARNING,
    HEADING_BOUNDARY_WARNING,
    MDNA_CHUNK_LIMIT,
    MDNA_LEAD_CHARS,
    MDNA_QUERY,
    MDNA_SEARCH_CANDIDATES,
    MDNA_SECTION_ITEM,
    NO_CONTEXT_WARNING,
    SEARCH_FALLBACK_WARNING,
    mdna_coverage_warnings,
    read_mdna_section,
    render_mdna_excerpts,
    search_mdna_chunks,
)
from tests.forecast_fixtures import GUIDANCE_CHUNK, HISTORY_CHUNK, make_chunk

LOCATE = "app.agents.specialized.forecasting_analyst.context.locate_section_chunks"
RETRIEVE = "app.agents.specialized.forecasting_analyst.context.retrieve_10k_narrative"
SECTION = [make_chunk("c1", GUIDANCE_CHUNK), make_chunk("c2", HISTORY_CHUNK)]


class TestReadMdnaSection(unittest.TestCase):
    def test_labeled_section_is_read_whole_without_a_search(self):
        with patch(LOCATE, return_value=(SECTION, "item_label")) as locate, patch(RETRIEVE) as retrieve:
            section = read_mdna_section("AAPL", 2025)
        locate.assert_called_once_with("AAPL", 2025, MDNA_SECTION_ITEM)
        retrieve.assert_not_called()
        self.assertEqual(section.chunks, tuple(SECTION))
        self.assertEqual(section.located_by, "item_label")

    def test_heading_located_section_keeps_how_it_was_found(self):
        with patch(LOCATE, return_value=(SECTION, "heading_boundary")), patch(RETRIEVE) as retrieve:
            section = read_mdna_section("AAPL", 2025)
        retrieve.assert_not_called()
        self.assertEqual(section.located_by, "heading_boundary")

    def test_unlocated_section_falls_back_to_a_filing_wide_outlook_search(self):
        with patch(LOCATE, return_value=([], "not_found")), patch(RETRIEVE, return_value=SECTION) as retrieve:
            section = read_mdna_section("AAPL", 2025)
        retrieve.assert_called_once_with(
            ticker="AAPL", fiscal_year=2025, query=MDNA_QUERY, section_item=None, limit=MDNA_SEARCH_CANDIDATES,
        )
        self.assertEqual(section.chunks, tuple(SECTION))
        self.assertEqual(section.located_by, "search_fallback")

    def test_search_drops_market_risk_and_risk_factor_chunks(self):
        hits = [
            make_chunk("r1", GUIDANCE_CHUNK, item="Item 1A"),
            make_chunk("m1", GUIDANCE_CHUNK, item="Item 7A"),
            *[make_chunk(f"b{i}", GUIDANCE_CHUNK, item="Item 1") for i in range(MDNA_CHUNK_LIMIT + 2)],
        ]
        with patch(RETRIEVE, return_value=hits):
            found = search_mdna_chunks("AAPL", 2025)
        self.assertEqual([c.chunk_id for c in found], [f"b{i}" for i in range(MDNA_CHUNK_LIMIT)])

    def test_lookup_failure_falls_back_to_the_search(self):
        with patch(LOCATE, side_effect=RuntimeError("db down")), patch(RETRIEVE, return_value=SECTION):
            section = read_mdna_section("AAPL", 2025)
        self.assertEqual(section.located_by, "search_fallback")

    def test_search_failure_leaves_no_context(self):
        with patch(LOCATE, return_value=([], "not_found")), patch(RETRIEVE, side_effect=RuntimeError("db down")):
            section = read_mdna_section("AAPL", 2025)
        self.assertEqual(section.chunks, ())
        self.assertEqual(section.located_by, "no_context")

    def test_search_returns_empty_on_failure(self):
        with patch(RETRIEVE, side_effect=RuntimeError("db down")):
            self.assertEqual(search_mdna_chunks("AAPL", 2025), [])


class TestRenderMdnaExcerpts(unittest.TestCase):
    def test_within_budget_every_chunk_is_whole(self):
        long_text = "Revenue grew. " * 100  # 1,400 chars: longer than the old 700-char cut
        chunks = [make_chunk("c1", long_text), make_chunk("c2", HISTORY_CHUNK)]
        excerpts, coverage = render_mdna_excerpts(chunks, keep_whole=set())
        self.assertEqual(coverage, "full_section")
        self.assertEqual([e["chunk_id"] for e in excerpts], ["c1", "c2"])
        self.assertEqual(excerpts[0]["text"], " ".join(long_text.split()))
        self.assertEqual(excerpts[0]["breadcrumb"], "Item 7 > MD&A")

    def test_over_budget_keeps_outlook_chunks_whole_and_cuts_the_rest(self):
        filler = "x" * 2_000
        chunks = [make_chunk("a", filler), make_chunk("b", filler), make_chunk("c", filler)]
        excerpts, coverage = render_mdna_excerpts(chunks, keep_whole={"b"}, char_budget=5_000)
        self.assertEqual(coverage, "budgeted_section")
        self.assertEqual([e["chunk_id"] for e in excerpts], ["a", "b", "c"])
        self.assertEqual(excerpts[0]["text"], "x" * MDNA_LEAD_CHARS + " [...]")
        self.assertEqual(excerpts[1]["text"], filler)
        self.assertEqual(excerpts[2]["text"], "x" * MDNA_LEAD_CHARS + " [...]")

    def test_over_budget_short_chunks_are_not_marked_as_cut(self):
        chunks = [make_chunk("a", "x" * 6_000), make_chunk("b", "short")]
        excerpts, _ = render_mdna_excerpts(chunks, keep_whole=set(), char_budget=5_000)
        self.assertEqual(excerpts[1]["text"], "short")

    def test_no_chunks_renders_nothing(self):
        self.assertEqual(render_mdna_excerpts([], keep_whole=set()), ([], "full_section"))

    def test_empty_content_renders_as_empty_text(self):
        chunk = make_chunk("n1", "")
        chunk.content = None
        excerpts, _ = render_mdna_excerpts([chunk], keep_whole=set())
        self.assertEqual(excerpts[0]["text"], "")


class TestMdnaCoverageWarnings(unittest.TestCase):
    def test_labeled_full_section_needs_no_warning(self):
        self.assertEqual(mdna_coverage_warnings("item_label", "full_section", "AAPL", 2025), [])

    def test_heading_boundary_warns(self):
        self.assertEqual(mdna_coverage_warnings("heading_boundary", None, "AAPL", 2025), [HEADING_BOUNDARY_WARNING])

    def test_search_fallback_names_the_filing(self):
        self.assertEqual(
            mdna_coverage_warnings("search_fallback", "full_section", "AAPL", 2025),
            [SEARCH_FALLBACK_WARNING.format(ticker="AAPL", fiscal_year=2025)],
        )

    def test_no_context_names_the_filing(self):
        self.assertEqual(
            mdna_coverage_warnings("no_context", None, "AAPL", 2025),
            [NO_CONTEXT_WARNING.format(ticker="AAPL", fiscal_year=2025)],
        )

    def test_budget_cut_warns_after_the_location_warning(self):
        self.assertEqual(
            mdna_coverage_warnings("heading_boundary", "budgeted_section", "AAPL", 2025),
            [HEADING_BOUNDARY_WARNING, BUDGETED_SECTION_WARNING],
        )


if __name__ == "__main__":
    unittest.main()
