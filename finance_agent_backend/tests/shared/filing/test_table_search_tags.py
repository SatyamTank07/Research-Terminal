"""The statement search asks for the table ingestion named by its iXBRL concepts before scoring captions.

Each test stores a made-up filing in a transaction that is rolled back, so it never depends on what is ingested.
"""

import unittest

from app.agents.shared.filing.table_search import retrieve_10k_tables
from app.database import SessionLocal
from app.models import Document, DocumentChunk

TICKER, YEAR = "ZZTST", 2031


class StatementTagSearchTests(unittest.TestCase):
    def setUp(self):
        self.db = SessionLocal()
        self.addCleanup(self.db.close)
        self.addCleanup(self.db.rollback)
        self.doc = Document(ticker=TICKER, company_name="Test Co", filing_type="10-K", fiscal_year=YEAR, source_filename="zztst-20311231.htm")
        self.db.add(self.doc)
        self.db.flush()
        self.index = 0

    def table(self, item: str, content: str, statement: str = None, score: int = 0) -> str:
        meta = {"chunk_type": "table", "table_format": "grid"}
        if statement:
            meta.update(statement=statement, statement_score=score)
        chunk = DocumentChunk(document_id=self.doc.id, item=item, breadcrumb=f"Test > {item}", chunk_type="table",
                              chunk_index=self.index, content=content, metadata_=meta)
        self.index += 1
        self.db.add(chunk)
        self.db.flush()
        return str(chunk.id)

    def find(self, statement_type: str):
        found = retrieve_10k_tables(TICKER, YEAR, statement_type=statement_type, db=self.db)
        return found[0].chunk_id if found else None

    def test_a_statement_worded_differently_is_found_by_its_tag(self):
        self.table("Item 8", "| | 2031 | 2030 |\n| Sales and revenues | 100 | 90 |\n| Operating profit | 10 | 9 |", "none")
        income = self.table("Item 8", "| | 2031 | 2030 |\n| Sales and revenues | 100 | 90 |\n| Profit per common share | 1.10 | 1.00 |", "income_statement", 5)

        self.assertEqual(self.find("income_statement"), income)

    def test_the_tagged_statement_beats_an_item_7_table_holding_the_caption_words(self):
        self.table("Item 7", "| | 2031 |\n| Net sales | 100 |\n| Net income | 10 |", "none")
        cash_flow = self.table("Item 8", "| Year Ended June 30, | 2031 |\n| Operations | |\n| Net income | 10 |\n| Investing | |", "cash_flow", 3)

        self.assertEqual(self.find("cash_flow"), cash_flow)

    def test_the_full_statement_outranks_a_partial_copy(self):
        self.table("Item 8", "| | 2031 |\n| Total assets | 900 |\n| Total liabilities and equity | 900 |", "balance_sheet", 2)
        full = self.table("Item 8", "| | 2031 |\n| Current assets | 400 |\n| Total assets | 900 |\n| Total liabilities and equity | 900 |", "balance_sheet", 6)

        self.assertEqual(self.find("balance_sheet"), full)

    def test_the_fullest_tagged_statement_wins_even_outside_item_8(self):
        self.table("Item 8", "| | 2031 |\n| Net income | 10 |\n| Diluted EPS | 1.1 |", "income_statement", 4)
        statement = self.table("Item 14", "| | 2031 |\n| Revenues | 100 |\n| Net income | 10 |\n| Diluted EPS | 1.1 |", "income_statement", 8)

        self.assertEqual(self.find("income_statement"), statement)

    def test_item_8_breaks_a_tie(self):
        self.table("Item 7", "| | 2031 |\n| Total assets | 900 |", "balance_sheet", 6)
        statement = self.table("Item 8", "| | 2031 |\n| Total assets | 900 |", "balance_sheet", 6)

        self.assertEqual(self.find("balance_sheet"), statement)

    def test_a_filing_without_tags_is_still_searched_by_its_captions(self):
        self.table("Item 8", "| Leases | 2031 |\n| Operating leases | 40 |")
        income = self.table("Item 8", "| | 2031 | 2030 |\n| Total net sales | 100 | 90 |\n| Net income | 10 | 9 |\n| Diluted earnings per share | 1.1 | 1.0 |")

        self.assertEqual(self.find("income_statement"), income)

    def keyword(self, word: str, limit: int):
        found = retrieve_10k_tables(TICKER, YEAR, keyword_filter=word, section_item=None, limit=limit, db=self.db)
        return [hit.chunk_id for hit in found]

    def test_a_keyword_search_lists_item_8_tables_before_earlier_items(self):
        mdna = self.table("Item 7", "| Quarter | Diluted EPS |\n| Q1 | 1.0 |")
        note = self.table("Item 8", "| | 2031 |\n| Diluted shares | 100 |")
        self.table("Item 1A", "| Diluted | 1 |")

        self.assertEqual(self.keyword("diluted", 2), [note, mdna])

    def test_the_keyword_cap_keeps_the_item_8_tables_not_the_first_in_the_filing(self):
        self.table("Item 7", "| Diluted | 1 |")
        self.table("Item 7", "| Diluted | 2 |")
        first = self.table("Item 8", "| Diluted | 3 |")
        second = self.table("Item 8", "| Diluted | 4 |")

        self.assertEqual(self.keyword("diluted", 2), [first, second])

    def test_an_item_8_table_beats_item_1a_and_unlabeled_tables(self):
        self.table("Item 1A", "| Diluted | 1 |")
        self.table(None, "| Diluted | 2 |")
        note = self.table("Item 8", "| Diluted | 3 |")

        self.assertEqual(self.keyword("diluted", 3)[0], note)
        self.assertEqual(len(self.keyword("diluted", 3)), 3)


if __name__ == "__main__":
    unittest.main()
