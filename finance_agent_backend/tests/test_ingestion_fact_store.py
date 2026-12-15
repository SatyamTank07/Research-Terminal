"""Ingestion keeps every tagged fact linked to the table chunk that prints it (sec_parser, chunker, fact_store)."""

import os
import shutil
import tempfile
import unittest

from app.services.ingestion.chunker import SECChunker
from app.services.ingestion.fact_store import chunk_ids_by_table, fact_rows
from app.services.ingestion.ixbrl_facts import Context, Fact, FilingFacts
from app.services.ingestion.sec_parser import SECParser
from tests.test_ingestion_statement_tags import (BALANCE, CASH_FINANCING, CASH_OPERATING_INVESTING, HEADER, NOTE,
                                                 PAGE_FOOTER)


TEXT_FACT = '<ix:nonFraction name="us-gaap:Revenues">7</ix:nonFraction>'


def parse(*body: str):
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "exco-20311231.htm")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<html><body>{HEADER}<div>Item 8. Financial Statements and Supplementary Data</div>"
                f"<p>Revenue grew to {TEXT_FACT} billion.</p>"
                f"{''.join(body)}</body></html>")
    try:
        metadata, sections = SECParser().parse(path)
    finally:
        shutil.rmtree(tmp, True)
    tables = [(str(i), c) for i, c in enumerate(SECChunker().chunk_document(metadata, sections)) if c.chunk_type == "table"]
    return metadata.facts, tables


def _by_concept(facts, local):
    return [fact for fact in facts.facts if fact.concept == f"us-gaap:{local}"]


class ParsedFactsTests(unittest.TestCase):
    def test_each_table_fact_links_to_the_chunk_of_its_table(self):
        facts, tables = parse(BALANCE, NOTE)
        by_table = chunk_ids_by_table((chunk_id, chunk.metadata) for chunk_id, chunk in tables)

        (assets,) = _by_concept(facts, "Assets")
        (lease,) = _by_concept(facts, "OperatingLeaseLiability")
        self.assertIn("Total assets", next(c.content for i, c in tables if i == by_table[assets.table_index]))
        self.assertIn("Operating lease", next(c.content for i, c in tables if i == by_table[lease.table_index]))
        self.assertEqual(assets.row_label, "Total assets")

    def test_a_statement_joined_over_a_page_break_keeps_both_tables(self):
        facts, tables = parse(CASH_OPERATING_INVESTING, PAGE_FOOTER, CASH_FINANCING)
        by_table = chunk_ids_by_table((chunk_id, chunk.metadata) for chunk_id, chunk in tables)

        self.assertEqual(len(tables), 1)
        self.assertEqual(len(tables[0][1].metadata["table_indices"]), 2)
        operating = _by_concept(facts, "NetCashProvidedByUsedInOperatingActivities")[0]
        financing = _by_concept(facts, "NetCashProvidedByUsedInFinancingActivities")[0]
        self.assertEqual(by_table[operating.table_index], by_table[financing.table_index])

    def test_a_fact_in_the_text_has_no_table(self):
        facts, _ = parse(BALANCE)
        (revenue,) = _by_concept(facts, "Revenues")
        self.assertIsNone(revenue.table_index)


class FactRowsTests(unittest.TestCase):
    def test_rows_resolve_period_dimensions_and_unit_and_link_only_known_tables(self):
        def fact(concept, context_id, table_index):
            return Fact(concept=concept, context_id=context_id, unit_id="usd", value=5e6, text="5", decimals=-6,
                        scale=6, negated=False, fact_format="", fact_id="", hidden=False, table_index=table_index,
                        row_label="Cash" if table_index is not None else "")

        filing = FilingFacts(
            contexts={"i": Context("i", None, "2031-12-31"),
                      "seg": Context("seg", "2031-01-01", "2031-12-31", {"us-gaap:StatementBusinessSegmentsAxis": "x:A"})},
            units={"usd": "iso4217:USD"},
            facts=[fact("us-gaap:Cash", "i", 3), fact("us-gaap:Revenues", "seg", 9), fact("us-gaap:Cash", "i", None)],
        )
        rows = fact_rows("doc-1", filing, {3: "chunk-a"})

        self.assertEqual([r.chunk_id for r in rows], ["chunk-a", None, None])  # table 9 was not kept as a chunk
        self.assertEqual((rows[0].period_start, rows[0].period_end, rows[0].unit), (None, "2031-12-31", "iso4217:USD"))
        self.assertEqual(rows[1].dimensions, {"us-gaap:StatementBusinessSegmentsAxis": "x:A"})
        self.assertEqual({r.document_id for r in rows}, {"doc-1"})

    def test_chunks_without_table_positions_are_skipped(self):
        self.assertEqual(chunk_ids_by_table([("a", {"table_indices": [0, 1]}), ("b", None), ("c", {})]),
                         {0: "a", 1: "a"})


if __name__ == "__main__":
    unittest.main()
