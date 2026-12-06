"""Items placed from the filing's own index and printed page numbers when it prints no usable "Item N" headings."""

import os
import shutil
import tempfile
import unittest
from collections import defaultdict

from app.services.ingestion.item_pages import page_number
from app.services.ingestion.sec_parser import SECParser

HEADER = ('<ix:header><ix:hidden><ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>'
          '<ix:nonNumeric name="dei:TradingSymbol">EXCO</ix:nonNumeric>'
          '<ix:nonNumeric name="dei:EntityRegistrantName">Example Holdings, Inc.</ix:nonNumeric>'
          '<ix:nonNumeric name="dei:DocumentPeriodEndDate">December 31, 2031</ix:nonNumeric></ix:hidden></ix:header>')
BREAK = '<div style="page-break-after:always"></div>'


def page(number: int, *lines: str) -> str:
    return "".join(f"<div>{line}</div>" for line in lines) + f"<div>{number} Example Holdings Inc.</div>{BREAK}"


CROSS_REFERENCE = page(
    60, "FORM 10-K CROSS-REFERENCE INDEX",
    "<table>"
    "<tr><td>Page(s)</td><td>PART I</td></tr>"
    "<tr><td>1</td><td>ITEM 1</td><td>About Example</td></tr>"
    "<tr><td>4</td><td>ITEM 1A.</td><td>Risk Factors</td></tr>"
    "<tr><td>6</td><td>ITEM 2</td><td>Properties</td></tr>"
    "<tr><td>6</td><td>ITEM 3</td><td>Legal Proceedings</td></tr>"
    "<tr><td>2 - 3,7 - 8</td><td>ITEM 7</td><td>Management's Discussion and Analysis of Financial Condition and Results of Operations</td></tr>"
    "<tr><td>7</td><td>ITEM 7A.</td><td>Quantitative and Qualitative Disclosures about Market Risks</td></tr>"
    "<tr><td>9</td><td>ITEM 8</td><td>Financial Statements and Supplementary Data</td></tr>"
    "<tr><td>59</td><td>ITEM 15</td><td>Exhibits and Financial Statement Schedules</td></tr>"
    "</table>",
)
INTEGRATED = (
    page(1, "ABOUT EXAMPLE", "Example makes widgets for customers around the world.")
    + page(2, "MANAGEMENT'S DISCUSSION AND ANALYSIS", "Sales grew because widget demand rose in every region.")
    + page(3, "Margins widened on lower input costs.")
    + page(4, "RISK FACTORS", "Demand for widgets may fall in a recession.")
    + page(5, "Suppliers may fail to deliver parts on time.")
    + page(6, "PROPERTIES", "We own two plants.", "LEGAL PROCEEDINGS", "We are party to routine litigation only.")
    + page(7, "LIQUIDITY", "Cash rose to fund expansion.", "QUANTITATIVE AND QUALITATIVE DISCLOSURES ABOUT MARKET RISKS",
           "Interest rate moves change our borrowing cost.")
    + page(8, "CRITICAL ACCOUNTING ESTIMATES", "Warranty reserves need judgement.")
    + page(9, "FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA", "Consolidated statement of income follows.")
    + CROSS_REFERENCE
)
NAMED_INDEX = (
    page(9, "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations",
         "The index to Management's Discussion and Analysis of Financial Condition and Results of Operations is presented in the Financial Table of Contents.",
         "Item 8. Financial Statements and Supplementary Data",
         "The index to Financial Statements and Supplementary Data is presented in the Financial Table of Contents.",
         "Item 9. Changes in and Disagreements With Accountants on Accounting and Financial Disclosure", "None.")
    + page(10, "Financial Table of Contents",
           "Management's Discussion and Analysis of Financial Condition and Results of Operations",
           "Key Financial Results 11", "Liquidity and Capital Resources 12",
           "Consolidated Financial Statements", "Consolidated Statement of Income 13",
           "Notes to the Consolidated Financial Statements", "Note 1 Summary of Significant Accounting Policies 14",
           "Supplemental Information on Oil and Gas Producing Activities - Unaudited 15")
    + page(11, "Key financial results: earnings rose on higher oil prices.")
    + page(12, "Liquidity stayed strong; debt fell.")
    + page(13, "Consolidated Statement of Income", "Sales and other operating revenues rose.")
    + page(14, "Note 1 Summary of Significant Accounting Policies", "Principles of consolidation apply.")
    + page(15, "Supplemental information on reserves.")
    + page(16, "Item 15. Exhibit and Financial Statement Schedules", "Exhibits are listed below.")
)


ITEM_FIRST_INDEX = page(
    60, "FORM 10-K CROSS REFERENCE INDEX Page(s)",
    "Part I",
    "Item 1. Business 1",
    "Item 1A. Risk Factors 4-5",
    "Item 1B. Unresolved Staff Comments Not applicable",
    "Item 2. Properties 6",
    "Item 3. Legal Proceedings 6",
    "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations 2-3, 7-8",
    "Item 7A. Quantitative and Qualitative Disclosures About Market Risk 7",
    "Item 8. Financial Statements and Supplementary Data 9",
    "Item 10. Directors, Executive Officers and Corporate Governance (a)",
    "Item 15. Exhibits and Financial Statement Schedules 59",
)


class ItemPagesTests(unittest.TestCase):
    def parse(self, body: str):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "exco-20311231.htm")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"<html><body>{HEADER}{body}</body></html>")
        metadata, sections = SECParser().parse(path)
        text = defaultdict(list)
        for section in sections:
            text[section.item].extend(b.content for b in section.blocks)
        return metadata, {item: "\n".join(parts) for item, parts in text.items()}

    def test_the_page_number_comes_from_the_footer(self):
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "29 Example Holdings Inc."]), 29)
        self.assertEqual(page_number(["Example Holdings | 2031 Annual Report | 47"]), 47)
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "6 2031 FORM 10-K"]), 6)
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "2031 FORM 10-K 7"]), 7)
        self.assertIsNone(page_number(["A long paragraph with 2031 and 450 million dollars in it and many more words."]))

    def test_a_filing_with_only_a_cross_reference_index_gets_its_items_from_it(self):
        metadata, text = self.parse(INTEGRATED)

        self.assertIn("Example makes widgets", text["Item 1"])
        self.assertIn("Sales grew", text["Item 7"])
        self.assertIn("Warranty reserves", text["Item 7"])
        self.assertNotIn("Interest rate moves", text["Item 7"])
        self.assertIn("Interest rate moves", text["Item 7A"])
        self.assertIn("Suppliers may fail", text["Item 1A"])
        self.assertIn("routine litigation", text["Item 3"])
        self.assertNotIn("two plants", text["Item 3"])
        self.assertIn("Consolidated statement of income follows", text["Item 8"])
        self.assertEqual(metadata.sections_located_by, "index")

    def test_an_index_printing_the_item_before_its_pages_is_read_the_same_way(self):
        metadata, text = self.parse(INTEGRATED.replace(CROSS_REFERENCE, ITEM_FIRST_INDEX))

        self.assertIn("Example makes widgets", text["Item 1"])
        self.assertIn("Warranty reserves", text["Item 7"])
        self.assertIn("Interest rate moves", text["Item 7A"])
        self.assertIn("routine litigation", text["Item 3"])
        self.assertIn("Consolidated statement of income follows", text["Item 8"])
        self.assertEqual(metadata.sections_located_by, "index")

    def test_items_pointing_to_a_named_index_get_its_pages(self):
        metadata, text = self.parse(NAMED_INDEX)

        self.assertIn("earnings rose on higher oil prices", text["Item 7"])
        self.assertIn("debt fell", text["Item 7"])
        self.assertNotIn("Principles of consolidation", text["Item 7"])
        for printed in ("Sales and other operating revenues rose", "Principles of consolidation", "reserves"):
            self.assertIn(printed, text["Item 8"])
        self.assertNotIn("Exhibits are listed", text["Item 8"])
        self.assertIn("Exhibits are listed", text["Item 15"])
        self.assertEqual(metadata.sections_located_by, "index")

    def test_a_filing_with_item_headings_keeps_them(self):
        metadata, text = self.parse(page(1, "Item 1. Business", "Example makes widgets for customers around the world.")
                                    + page(2, "Item 1A. Risk Factors", "Demand may fall in a recession."))

        self.assertIn("Example makes widgets", text["Item 1"])
        self.assertIn("Demand may fall", text["Item 1A"])
        self.assertEqual(metadata.sections_located_by, "headings")

    def test_a_statement_split_by_a_page_break_is_still_joined(self):
        fact = lambda name, value: f'<ix:nonFraction name="us-gaap:{name}">{value}</ix:nonFraction>'
        first = (f"<table><tr><td></td><td>2031</td></tr><tr><td>Operating</td><td>{fact('NetCashProvidedByUsedInOperatingActivities', '500')}</td></tr>"
                 f"<tr><td>Investing</td><td>{fact('NetCashProvidedByUsedInInvestingActivities', '(200)')}</td></tr></table>")
        second = (f"<table><tr><td></td><td>2031</td></tr><tr><td>Financing</td><td>{fact('NetCashProvidedByUsedInFinancingActivities', '(250)')}</td></tr></table>")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "exco-20311231.htm")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"<html><body>{HEADER}<div>Item 8. Financial Statements and Supplementary Data</div>{first}"
                    f"<div>47</div>{BREAK}{second}</body></html>")
        _, sections = SECParser().parse(path)
        tables = [b for s in sections for b in s.blocks if b.block_type == "table"]

        self.assertEqual([t.statement.kind for t in tables], ["cash_flow"])

    def test_a_joined_statement_is_placed_with_its_page(self):
        fact = lambda name, value: f'<ix:nonFraction name="us-gaap:{name}">{value}</ix:nonFraction>'
        title = "<table><tr><td>Consolidated Balance Sheet</td><td>Financial Table of Contents</td></tr></table>"
        balance = (f"<table><tr><td></td><td>2031</td></tr><tr><td>Total assets</td><td>{fact('Assets', '900')}</td></tr>"
                   f"<tr><td>Total liabilities and equity</td><td>{fact('LiabilitiesAndStockholdersEquity', '900')}</td></tr></table>")
        filing = NAMED_INDEX.replace(page(13, "Consolidated Statement of Income", "Sales and other operating revenues rose."),
                                     page(13, title + balance))
        _, text = self.parse(filing)

        self.assertIn("Total liabilities and equity", text["Item 8"])


if __name__ == "__main__":
    unittest.main()
