"""Items placed from the filing's own index and printed page numbers when it prints no usable "Item N" headings."""

import os
import shutil
import tempfile
import unittest
from collections import defaultdict

from app.services.ingestion.item_pages import first_use_only, page_number
from app.services.ingestion.sec_parser import SECParser

HEADER = ('<ix:header><ix:hidden><ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>'
          '<ix:nonNumeric name="dei:TradingSymbol">EXCO</ix:nonNumeric>'
          '<ix:nonNumeric name="dei:EntityRegistrantName">Example Holdings, Inc.</ix:nonNumeric>'
          '<ix:nonNumeric name="dei:DocumentPeriodEndDate">December 31, 2031</ix:nonNumeric></ix:hidden></ix:header>')
BREAK = '<div style="page-break-after:always"></div>'


def page(number: int | str, *lines: str, footer: str = "{n} Example Holdings Inc.") -> str:
    return "".join(f"<div>{line}</div>" for line in lines) + f"<div>{footer.format(n=number)}</div>{BREAK}"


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


class _ParsedFilingCase(unittest.TestCase):
    def parse(self, body: str):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        path = os.path.join(tmp, "exco-20311231.htm")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"<html><body>{HEADER}{body}</body></html>")
        metadata, sections = SECParser().parse(path)
        self.sections = sections
        text = defaultdict(list)
        for section in sections:
            text[section.item].extend(b.content for b in section.blocks)
        return metadata, {item: "\n".join(parts) for item, parts in text.items()}


# Item 1 keeps its heading, Item 1A is placed from the index (pages 2-3), and the index page itself is no item's.
HEADING_THEN_PLACED = (
    page(1, "Item 1. Business", "Example makes widgets for customers around the world.")
    + page(2, "RISK FACTORS", "Demand for widgets may fall in a recession.")
    + page(3, "Suppliers may fail to deliver parts on time.")
    + "{after}"
    + page(60, "FORM 10-K CROSS-REFERENCE INDEX",
           "<table>"
           "<tr><td>1</td><td>ITEM 1</td><td>Business</td></tr>"
           "<tr><td>2 - 3</td><td>ITEM 1A.</td><td>Risk Factors</td></tr>"
           "<tr><td>5</td><td>ITEM 2</td><td>Properties</td></tr>"
           "<tr><td>5</td><td>ITEM 3</td><td>Legal Proceedings</td></tr>"
           "<tr><td>6</td><td>ITEM 7</td><td>Management's Discussion and Analysis of Financial Condition and Results of Operations</td></tr>"
           "<tr><td>7</td><td>ITEM 8</td><td>Financial Statements and Supplementary Data</td></tr>"
           "</table>")
)


class ItemPagesTests(_ParsedFilingCase):
    def test_the_page_number_comes_from_the_footer(self):
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "29 Example Holdings Inc."]), 29)
        self.assertEqual(page_number(["Example Holdings | 2031 Annual Report | 47"]), 47)
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "6 2031 FORM 10-K"]), 6)
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "2031 FORM 10-K 7"]), 7)
        self.assertIsNone(page_number(["A long paragraph with 2031 and 450 million dollars in it and many more words."]))

    def test_a_prefixed_page_number_is_no_plain_page(self):
        self.assertIsNone(page_number(["A long paragraph that keeps going for a while.", "F-7 Example Holdings Inc."]))
        self.assertIsNone(page_number(["A long paragraph that keeps going for a while.", "Example Holdings F-7"]))
        self.assertEqual(page_number(["A long paragraph that keeps going for a while.", "Example Holdings - 7"]), 7)
        self.assertEqual(first_use_only([1, 2, 2, None, 3, 1, 4, 2]), [1, 2, 2, None, 3, None, 4, None])

    def test_appended_pages_numbered_with_a_prefix_are_not_filed_under_the_item_with_the_same_number(self):
        _, text = self.parse(INTEGRATED + page("F-4", "Note 3 covers the lease liabilities.", footer="Example Holdings {n}")
                                + page("F-5", "Note 4 covers goodwill.", footer="Example Holdings {n}"))

        self.assertIn("Suppliers may fail", text["Item 1A"])
        for item, printed in text.items():
            if item != "Cover Page":
                self.assertNotIn("lease liabilities", printed)
                self.assertNotIn("covers goodwill", printed)

    def test_pages_whose_numbering_restarts_are_not_filed_under_the_item_with_the_same_number(self):
        _, text = self.parse(INTEGRATED + page(4, "The annual report restates its own risk review.") + page(5, "Second annual report page."))

        self.assertIn("Demand for widgets", text["Item 1A"])
        for item, printed in text.items():
            if item != "Cover Page":
                self.assertNotIn("annual report restates", printed)
                self.assertNotIn("Second annual report page", printed)

    def test_text_no_range_covers_after_placed_content_does_not_reopen_the_last_heading_item(self):
        _, text = self.parse(HEADING_THEN_PLACED.format(after=page(4, "A closing letter nobody indexed.")))

        self.assertIn("Demand for widgets", text["Item 1A"])
        self.assertIn("Example makes widgets", text["Item 1"])
        for item, printed in text.items():
            if item != "Cover Page":
                self.assertNotIn("closing letter", printed)
                self.assertNotIn("CROSS-REFERENCE INDEX", printed)
        self.assertEqual([s.heading for s in self.sections if s.item == "Item 1"], ["Item 1. Business"])

    def test_a_part_heading_after_placed_content_does_not_make_the_placed_item_the_flow(self):
        _, text = self.parse(HEADING_THEN_PLACED.format(after=page(4, "PART II", "A closing letter nobody indexed.")))

        self.assertNotIn("closing letter", text["Item 1A"])
        self.assertNotIn("closing letter", text["Item 1"])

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


def statement_page(number: int, *lines: str) -> str:
    facts = ('<table><tr><td></td><td>2031</td></tr>'
             '<tr><td>Revenues</td><td><ix:nonFraction name="us-gaap:Revenues">100</ix:nonFraction></td></tr>'
             '<tr><td>Diluted EPS</td><td><ix:nonFraction name="us-gaap:EarningsPerShareDiluted">1.10</ix:nonFraction></td></tr></table>')
    return page(number, *lines, facts)


PART_FILING = (
    page(20, "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations",
         "Reference is made to the section entitled “Management's Discussion and Analysis of Financial Condition and Results of Operations” in the Financial Section of this report.",
         "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
         "Reference is made to the section entitled “Market Risks” in the Financial Section of this report.",
         "Item 8. Financial Statements and Supplementary Data",
         "Reference is made to the following in the Financial Section of this report: consolidated financial statements beginning with the section entitled “Report of Independent Registered Public Accounting Firm” and continuing through Note 2; and “Frequently Used Terms”.",
         "Item 9. Changes in and Disagreements With Accountants on Accounting and Financial Disclosure", "None.",
         "Item 15. Exhibits and Financial Statement Schedules", "Exhibits are listed in the index.")
    + page(28, "FINANCIAL SECTION", "TABLE OF CONTENTS", "Frequently Used Terms 29",
           "Management's Discussion and Analysis of Financial Condition and Results of Operations",
           "Overview 30", "Liquidity 31", "Market Risks 32", "Critical Accounting Estimates 33",
           "Report of Independent Registered Public Accounting Firm 34",
           "Consolidated Financial Statements", "Statement of Income 35",
           "Notes to Consolidated Financial Statements", "1. Accounting Policies 36", "2. Earnings Per Share 37", "3. Segments 38")
    + page(29, "FREQUENTLY USED TERMS", "Proved reserves means oil we expect to produce.")
    + page(30, "OVERVIEW", "Earnings rose on higher volumes.")
    + page(31, "LIQUIDITY", "Cash funded the buyback.")
    + page(32, "MARKET RISKS", "Oil price moves change earnings.")
    + page(33, "CRITICAL ACCOUNTING ESTIMATES", "Reserves need judgement.")
    + page(34, "REPORT OF INDEPENDENT REGISTERED PUBLIC ACCOUNTING FIRM", "We audited the statements.")
    + statement_page(35, "STATEMENT OF INCOME")
    + page(36, "1. ACCOUNTING POLICIES", "Principles of consolidation apply.")
    + page(37, "2. EARNINGS PER SHARE", "Basic and diluted earnings per share.")
    + page(38, "3. SEGMENTS", "Upstream and downstream segments.")
)
CAPTION_FILING = (
    page(30, "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations.",
         "See the information under the caption “Management's Discussion and Analysis.”",
         "Item 7A. Quantitative and Qualitative Disclosures About Market Risk.",
         "See the information under “Management's Discussion and Analysis,” under “Financial Instrument Market Risk Information” and in Note 26.",
         "Item 8. Financial Statements and Supplementary Data.", "See the Consolidated Financial Statements and notes thereto.",
         "Item 16. Form 10-K Summary.", "None.")
    + page(32, "MANAGEMENT'S DISCUSSION AND ANALYSIS", "Sales rose in every region.")
    + page(33, "Margins widened.", "FINANCIAL INSTRUMENT MARKET RISK INFORMATION", "A 10% rate move changes interest cost.")
    + statement_page(34, "STATEMENTS OF CONSOLIDATED INCOME")
    + page(35, "NOTES TO CONSOLIDATED FINANCIAL STATEMENTS", "Principles of consolidation apply.")
)


TIED_FILING = (
    page(30, "Item 3. Legal Proceedings",
         "The material set forth in the section titled “Legal Proceedings” in Note 16 of our Notes to Consolidated Financial Statements is incorporated herein by reference.",
         "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
         "Information required by Item 7A appears in Note 4 — “Derivative financial instruments,” of Part II, Item 8 “Financial Statements and Supplementary Data.”",
         "Item 8. Financial Statements and Supplementary Data", "The statements follow.")
    + statement_page(31, "CONSOLIDATED STATEMENTS OF INCOME")
    + page(32, "4. DERIVATIVE FINANCIAL INSTRUMENTS", "Swaps hedge rate moves.",
           "16. COMMITMENTS AND CONTINGENCIES", "LEGAL PROCEEDINGS", "A patent claim is pending.",
           "Item 9. Changes in and Disagreements With Accountants on Accounting and Financial Disclosure", "None.")
)


INSIDE_AN_ITEM_FILING = (
    page(30, "Item 3. Legal Proceedings", "See the discussion under “Legal Proceedings” under Note 14.",
         "Item 8. Financial Statements and Supplementary Data", "The statements follow.")
    + statement_page(31, "CONSOLIDATED STATEMENTS OF INCOME")
    + page(32, "14. CONTINGENCIES", "LEGAL PROCEEDINGS", "A patent claim is pending.",
           "15. SUBSEQUENT EVENTS", "A dividend was declared.",
           "Item 9. Changes in and Disagreements With Accountants on Accounting and Financial Disclosure", "None.")
)


class TitledPointerTests(_ParsedFilingCase):
    def test_quoted_sections_in_a_part_with_its_own_contents_are_placed_by_that_contents(self):
        metadata, text = self.parse(PART_FILING)

        self.assertIn("Earnings rose", text["Item 7"])
        self.assertIn("Reserves need judgement", text["Item 7"])
        self.assertIn("Oil price moves", text["Item 7A"])
        self.assertNotIn("Oil price moves", text["Item 7"])
        for printed in ("We audited the statements", "Principles of consolidation", "Basic and diluted", "Proved reserves"):
            self.assertIn(printed, text["Item 8"])
        self.assertNotIn("Upstream and downstream", text["Item 8"])
        self.assertEqual(metadata.sections_located_by, "index")

    def test_quoted_captions_are_placed_from_their_headings_and_item_8_from_the_statements_after_the_items(self):
        metadata, text = self.parse(CAPTION_FILING)

        self.assertIn("Sales rose", text["Item 7"])
        self.assertIn("Margins widened", text["Item 7"])
        self.assertNotIn("A 10% rate move", text["Item 7"])
        self.assertIn("A 10% rate move", text["Item 7A"])
        self.assertNotIn("Principles of consolidation", text["Item 7A"])
        self.assertIn("Principles of consolidation", text["Item 8"])

    def test_statements_printed_inside_another_item_stay_where_they_are(self):
        inside = (page(30, "Item 8. Financial Statements and Supplementary Data",
                       "The information required by this item is set forth in our Consolidated Financial Statements and Notes thereto.",
                       "Item 15. Exhibits and Financial Statement Schedules", "The following financial statements are filed:")
                  + statement_page(31, "CONSOLIDATED STATEMENTS OF INCOME")
                  + page(32, "Item 16. Form 10-K Summary", "None."))
        metadata, text = self.parse(inside)

        self.assertNotIn("Diluted EPS", text["Item 8"])
        self.assertIn("Diluted EPS", text["Item 15"])
        self.assertEqual(metadata.sections_located_by, "headings")


    def test_a_quoted_title_tied_to_a_note_or_an_item_stays_a_pointer(self):
        metadata, text = self.parse(TIED_FILING)

        self.assertNotIn("A patent claim", text["Item 3"])
        self.assertNotIn("Swaps hedge", text["Item 7A"])
        self.assertIn("A patent claim", text["Item 8"])
        self.assertEqual(metadata.sections_located_by, "headings")


    def test_a_quoted_heading_inside_a_later_item_stays_in_that_item(self):
        metadata, text = self.parse(INSIDE_AN_ITEM_FILING)

        self.assertNotIn("A patent claim", text["Item 3"])
        self.assertIn("A patent claim", text["Item 8"])
        self.assertIn("A dividend was declared", text["Item 8"])


if __name__ == "__main__":
    unittest.main()
