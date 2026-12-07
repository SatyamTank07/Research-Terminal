"""Audit window and statement fetch: which filings the Financial Auditor reads."""

import unittest
from unittest.mock import MagicMock, patch

from app.agents.specialized.financial_auditor.context.fetch import (
    DEBT_NOTE_KEYWORDS,
    FOOTNOTE_CHAR_BUDGET,
    FOOTNOTE_KEYWORDS,
    STATEMENT_TYPES,
    SUPPORTING_NOTE_KEYWORDS,
    fetch_debt_note_tables,
    fetch_footnote_tables,
    fetch_statement_tables,
    fetch_supporting_tables,
    resolve_audit_window,
)

RETRIEVE = "app.agents.specialized.financial_auditor.context.fetch.retrieve_10k_tables"


class TestAuditWindow(unittest.TestCase):
    def test_three_years_ending_at_the_target_year_by_default(self):
        self.assertEqual(resolve_audit_window(2025, None), [2023, 2024, 2025])

    def test_five_years_when_every_filing_in_the_span_exists(self):
        self.assertEqual(resolve_audit_window(2025, [2025, 2024, 2023, 2022, 2021]), [2021, 2022, 2023, 2024, 2025])

    def test_four_years_when_the_fifth_filing_is_missing(self):
        self.assertEqual(resolve_audit_window(2025, [2025, 2024, 2023, 2022]), [2022, 2023, 2024, 2025])

    def test_a_gap_in_the_filings_keeps_the_three_year_window(self):
        self.assertEqual(resolve_audit_window(2025, [2025, 2024, 2022]), [2023, 2024, 2025])

    def test_later_filings_do_not_extend_the_window(self):
        self.assertEqual(resolve_audit_window(2023, [2026, 2025, 2024, 2023]), [2021, 2022, 2023])


class TestFetchStatementTables(unittest.TestCase):
    def test_reads_the_target_filing_and_up_to_two_prior_filings_newest_first(self):
        hit = MagicMock()
        hit.model_dump.return_value = {"chunk_id": "c"}
        with patch("app.database.SessionLocal") as session, patch(RETRIEVE, return_value=[hit]) as retrieve:
            tables = fetch_statement_tables("AAPL", 2025, [2025, 2024, 2023, 2022])
        years = [c.args[1] for c in retrieve.call_args_list]
        self.assertEqual(years, [y for y in (2025, 2024, 2023) for _ in STATEMENT_TYPES])
        self.assertEqual({st: len(v) for st, v in tables.items()}, {st: 3 for st in STATEMENT_TYPES})
        session.return_value.close.assert_called_once()

    def test_a_database_error_returns_no_tables(self):
        with patch("app.database.SessionLocal"), patch(RETRIEVE, side_effect=RuntimeError("db down")):
            self.assertEqual(fetch_statement_tables("AAPL", 2025, [2025]), {})


def _table(chunk_id, chars=100):
    hit = MagicMock()
    hit.chunk_id = chunk_id
    hit.table_markdown = "x" * chars
    hit.model_dump.return_value = {"chunk_id": chunk_id}
    return hit


class TestFetchFootnoteTables(unittest.TestCase):
    def _fetch(self, side_effect, exclude=()):
        with patch("app.database.SessionLocal"), patch(RETRIEVE, side_effect=side_effect) as retrieve:
            tables = fetch_footnote_tables("TSLA", 2025, exclude)
        return [t["chunk_id"] for t in tables], retrieve

    def test_one_search_per_keyword_on_the_target_filing(self):
        _, retrieve = self._fetch(lambda *a, **k: [])
        self.assertEqual([c.kwargs["keyword_filter"] for c in retrieve.call_args_list], list(FOOTNOTE_KEYWORDS))
        self.assertEqual({c.args[:2] for c in retrieve.call_args_list}, {("TSLA", 2025)})

    def test_each_table_once_in_keyword_order_and_statement_tables_skipped(self):
        hits = {"restructuring": [_table("r1"), _table("is")], "impairment": [_table("r1"), _table("i1")]}
        ids, _ = self._fetch(lambda *a, keyword_filter, **k: hits.get(keyword_filter, []), exclude={"is"})
        self.assertEqual(ids, ["r1", "i1"])

    def test_whole_tables_are_kept_while_they_fit_the_budget(self):
        hits = {"restructuring": [_table("big", FOOTNOTE_CHAR_BUDGET - 50), _table("too_big", 100), _table("fits", 50)]}
        ids, _ = self._fetch(lambda *a, keyword_filter, **k: hits.get(keyword_filter, []))
        self.assertEqual(ids, ["big", "fits"])

    def test_a_failed_search_is_skipped(self):
        def search(*a, keyword_filter, **k):
            if keyword_filter == "restructuring":
                raise RuntimeError("timeout")
            return [_table("i1")] if keyword_filter == "impairment" else []
        ids, _ = self._fetch(search)
        self.assertEqual(ids, ["i1"])


class TestFetchDebtNoteTables(unittest.TestCase):
    def test_searches_each_filing_the_statements_come_from(self):
        with patch("app.database.SessionLocal"), patch(RETRIEVE, side_effect=lambda t, fy, **k: [_table(f"d{fy}")]) as retrieve:
            tables = fetch_debt_note_tables("AMZN", 2025, [2025, 2024, 2023, 2022])
        self.assertEqual(
            [(c.args[1], c.kwargs["keyword_filter"]) for c in retrieve.call_args_list],
            [(fy, kw) for fy in (2025, 2024, 2023) for kw in DEBT_NOTE_KEYWORDS],
        )
        self.assertEqual([t["chunk_id"] for t in tables], ["d2025", "d2024", "d2023"])  # each table once

    def test_a_database_error_keeps_what_was_found(self):
        def search(ticker, fy, **kwargs):
            if fy == 2024:
                raise RuntimeError("db down")
            return [_table(f"d{fy}")]

        with patch("app.database.SessionLocal"), patch(RETRIEVE, side_effect=search):
            tables = fetch_debt_note_tables("AMZN", 2025, [2025, 2024])
        self.assertEqual([t["chunk_id"] for t in tables], ["d2025"])


class TestFetchSupportingTables(unittest.TestCase):
    def test_searches_every_item_of_each_filing_once_per_keyword(self):
        with patch("app.database.SessionLocal"), patch(RETRIEVE, side_effect=lambda t, fy, **k: [_table(f"s{fy}")]) as retrieve:
            tables = fetch_supporting_tables("AMD", 2025, [2025, 2024])
        self.assertEqual(
            [(c.args[1], c.kwargs["keyword_filter"]) for c in retrieve.call_args_list],
            [(fy, kw) for fy in (2025, 2024) for kw in SUPPORTING_NOTE_KEYWORDS],
        )
        self.assertTrue(all(c.kwargs["section_item"] is None for c in retrieve.call_args_list))
        self.assertEqual([t["chunk_id"] for t in tables], ["s2025", "s2024"])


if __name__ == "__main__":
    unittest.main()
