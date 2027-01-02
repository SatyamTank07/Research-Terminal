"""Backfilling facts for stored filings (app/services/ingestion/backfill_facts.py): fresh tables matched to stored chunks."""

import unittest
from types import SimpleNamespace

from app.services.ingestion.backfill_facts import Backfilled, match_tables


def fresh(content, positions):
    return SimpleNamespace(content=content, metadata={"table_indices": positions})


def stored(chunk_id, content):
    return SimpleNamespace(id=chunk_id, content=content, metadata_={})


class MatchTablesTests(unittest.TestCase):
    def test_tables_match_stored_chunks_by_content_in_reading_order(self):
        by_table, tables, matched = match_tables(
            [fresh("balance", [3]), fresh("note", [5]), fresh("note", [7]), fresh("cash flow", [9, 10])],
            [stored("a", "balance"), stored("b", "note"), stored("c", "note"), stored("d", "cash flow")],
        )
        self.assertEqual({k: v.id for k, v in by_table.items()}, {3: "a", 5: "b", 7: "c", 9: "d", 10: "d"})
        self.assertEqual((tables, matched), (4, 4))

    def test_a_table_with_no_stored_chunk_is_counted_and_left_unlinked(self):
        by_table, tables, matched = match_tables([fresh("changed", [1]), fresh("note", [2])], [stored("b", "note")])
        self.assertEqual({k: v.id for k, v in by_table.items()}, {2: "b"})
        self.assertEqual((tables, matched), (2, 1))


class TotalsTests(unittest.TestCase):
    def test_totals_add_up_and_read_as_one_line(self):
        total = Backfilled()
        total.add(Backfilled(facts=10, in_tables=8, linked=8, tables=2, tables_matched=2))
        total.add(Backfilled(facts=5, in_tables=4, linked=3, tables=1, tables_matched=0))
        self.assertEqual(total.line(), "facts 15 (in tables 12, linked to a chunk 11); table chunks matched 2/3")


if __name__ == "__main__":
    unittest.main()
