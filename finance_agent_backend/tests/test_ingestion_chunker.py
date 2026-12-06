"""The chunker stores every word of a section: short text is never dropped, and the section starts with its heading."""

import os
import shutil
import tempfile
import unittest

from app.services.ingestion.chunker import SECChunker
from app.services.ingestion.sec_parser import ParsedBlock, ParsedSection, SECFilingMetadata, SECParser

METADATA = SECFilingMetadata(ticker="EXCO", company_name="Example Holdings, Inc.", filing_type="10-K", fiscal_year=2031)
LONG = "Example Holdings sells widgets to customers in many countries through distributors and its own stores. " * 4
TABLE = "| | 2031 |\n| :--- | :--- |\n| Operating leases | 40 |"


def text(content: str) -> ParsedBlock:
    return ParsedBlock(block_type="text", content=content)


def table(content: str = TABLE) -> ParsedBlock:
    return ParsedBlock(block_type="table", content=content, table_data=[["", "2031"], ["Operating leases", "40"]])


def chunks(*blocks: ParsedBlock, heading: str = ""):
    section = ParsedSection(part="PART II", item="Item 8", title="Financial Statements and Supplementary Data", blocks=list(blocks), heading=heading)
    return SECChunker().chunk_document(METADATA, [section])


class ShortTextTests(unittest.TestCase):
    def test_a_short_sentence_before_a_table_opens_the_table_chunk(self):
        stored = chunks(text(LONG), text("Lease balances were as follows (in millions):"), table())

        self.assertEqual([c.chunk_type for c in stored], ["narrative", "table"])
        self.assertTrue(stored[1].content.startswith("Lease balances were as follows (in millions):\n\n| | 2031 |"))
        self.assertIn("as follows (in millions)", stored[1].embedding_input)

    def test_a_short_last_sentence_joins_the_chunk_before_it(self):
        stored = chunks(text(LONG), table(), text("This item should be read with Item 1A."))

        self.assertEqual([c.chunk_type for c in stored], ["narrative", "table"])
        self.assertTrue(stored[0].content.endswith("This item should be read with Item 1A."))

    def test_a_section_of_one_short_sentence_is_stored(self):
        stored = chunks(text("None."))

        self.assertEqual([(c.chunk_type, c.content) for c in stored], [("narrative", "None.")])

    def test_no_word_is_lost(self):
        blocks = [text("Short intro."), table(), text(LONG), text("A closing remark."), table(), text("Last words.")]
        stored = chunks(*blocks)

        joined = " ".join(c.content for c in stored)
        for block in blocks:
            self.assertIn(block.content.strip(), joined)


class HeadingTests(unittest.TestCase):
    def test_the_section_starts_with_its_printed_heading_once(self):
        heading = "Item 7A. Quantitative and Qualitative Disclosures About Market Risk"
        stored = chunks(text(LONG), text(LONG), text(LONG), heading=heading)

        self.assertTrue(stored[0].content.startswith(heading + "\n\n"))
        self.assertEqual(sum(c.content.count(heading) for c in stored), 1)

    def test_a_heading_right_before_a_table_opens_the_table_chunk(self):
        heading = "Item 8. Financial Statements and Supplementary Data"
        stored = chunks(table(), heading=heading)

        self.assertEqual([c.chunk_type for c in stored], ["table"])
        self.assertTrue(stored[0].content.startswith(heading))


class ParsedHeadingTests(unittest.TestCase):
    HEADER = ('<ix:header><ix:hidden><ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>'
              '<ix:nonNumeric name="dei:TradingSymbol">EXCO</ix:nonNumeric>'
              '<ix:nonNumeric name="dei:EntityRegistrantName">Example Holdings, Inc.</ix:nonNumeric>'
              '<ix:nonNumeric name="dei:DocumentPeriodEndDate">December 31, 2031</ix:nonNumeric></ix:hidden></ix:header>')

    def stored(self, body: str):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "exco-20311231.htm")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"<html><body>{self.HEADER}{body}</body></html>")
        metadata, sections = SECParser().parse(path)
        return [c for c in SECChunker().chunk_document(metadata, sections) if c.item == "Item 7A"]

    def test_the_printed_item_heading_opens_its_stored_text(self):
        stored = self.stored("<div>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</div>"
                             f"<div>{LONG}</div><div>Item 8. Financial Statements and Supplementary Data</div><div>{LONG}</div>")

        self.assertTrue(stored[0].content.startswith("Item 7A. Quantitative and Qualitative Disclosures About Market Risk\n\n"))

    def test_a_heading_split_over_two_elements_is_stored_whole(self):
        stored = self.stored("<div>Item 7A.</div><div>Quantitative and Qualitative Disclosures About Market Risk</div>"
                             f"<div>{LONG}</div><div>Item 8. Financial Statements and Supplementary Data</div><div>{LONG}</div>")

        self.assertIn("Quantitative and Qualitative Disclosures About Market Risk", stored[0].content.split("\n\n")[0])
        self.assertTrue(stored[0].content.startswith("Item 7A."))


if __name__ == "__main__":
    unittest.main()
