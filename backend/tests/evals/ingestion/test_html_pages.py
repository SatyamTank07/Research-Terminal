"""Items placed by the filing's own index and its printed page numbers (integrated-report layouts)."""

import unittest

from evals.ingestion.html_pages import PagedLine, item_ranges, page_number, paged_lines, sections_from_pages
from evals.ingestion.html_sections import sections_from_html
from evals.ingestion.html_pointers import read_pointer

BREAK = '<div style="page-break-after:always"></div>'


def page(number: int | str, *lines: str, footer: str = "{n} Example Holdings Inc.") -> str:
    body = "".join(f"<div>{line}</div>" for line in lines)
    return f"{body}<div>{footer.format(n=number)}</div>{BREAK}"


CROSS_REFERENCE = page(
    60,
    "FORM 10-K CROSS-REFERENCE INDEX",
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


class PageNumberTests(unittest.TestCase):
    def test_the_footer_gives_the_page_number(self):
        self.assertEqual(page_number(["Some text here that runs long.", "29 Example Holdings Inc."]), 29)
        self.assertEqual(page_number(["Some text here that runs long.", "30"]), 30)
        self.assertEqual(page_number(["Example Holdings | 2031 Annual Report | 47"]), 47)
        self.assertEqual(page_number(["Some text here that runs long.", "6 2031 FORM 10-K"]), 6)
        self.assertEqual(page_number(["Some text here that runs long.", "2031 FORM 10-K 7"]), 7)

    def test_a_prefixed_page_number_is_no_plain_page(self):
        self.assertIsNone(page_number(["Some text here that runs long.", "F-7 Example Holdings Inc."]))
        self.assertIsNone(page_number(["Some text here that runs long.", "Example Holdings F-7"]))
        self.assertEqual(page_number(["Some text here that runs long.", "Example Holdings - 7"]), 7)

    def test_a_page_reusing_an_earlier_number_has_none_unless_it_is_the_same_page_split_by_a_break(self):
        lines = paged_lines(page(1, "A") + page(2, "B") + page(2, "B again") + page(1, "Restart"))

        self.assertEqual([l.page for l in lines if l.text in ("A", "B", "B again", "Restart")], [1, 2, 2, None])

    def test_a_page_without_a_footer_number_has_none(self):
        self.assertIsNone(page_number(["A long paragraph with 2031 and 450 million dollars in it and many more words."]))

    def test_lines_carry_their_page(self):
        lines = paged_lines(page(4, "RISK FACTORS") + page(5, "More risks."))

        self.assertEqual([(l.text, l.page) for l in lines if not l.text[0].isdigit()], [("RISK FACTORS", 4), ("More risks.", 5)])


class CrossReferenceTests(unittest.TestCase):
    def test_the_index_gives_each_item_its_pages(self):
        ranges = item_ranges(paged_lines(INTEGRATED), pointers={})

        self.assertEqual(ranges["1"], [range(1, 2)])  # until the next listed start (2), Item 7's explicit range
        self.assertEqual(ranges["7"], [range(2, 4), range(7, 9)])
        self.assertEqual(ranges["1A"], [range(4, 6)])
        self.assertEqual(ranges["7A"], [range(7, 8)])  # a single page never runs into another item's explicit range
        self.assertEqual(ranges["8"], [range(9, 59)])

    def test_each_item_gets_the_text_of_its_pages_split_by_headings_on_shared_pages(self):
        sections = sections_from_pages(paged_lines(INTEGRATED), item_ranges(paged_lines(INTEGRATED), pointers={}))

        self.assertIn("Example makes widgets", sections["1"].text)
        self.assertIn("Sales grew", sections["7"].text)
        self.assertIn("Cash rose", sections["7"].text)
        self.assertIn("Warranty reserves", sections["7"].text)
        self.assertNotIn("Interest rate moves", sections["7"].text)
        self.assertIn("Interest rate moves", sections["7A"].text)
        self.assertIn("Suppliers may fail", sections["1A"].text)
        self.assertIn("routine litigation", sections["3"].text)
        self.assertNotIn("two plants", sections["3"].text)

    def test_pages_numbered_with_a_prefix_or_restarting_the_numbering_belong_to_no_item(self):
        lines = paged_lines(INTEGRATED + page("F-4", "Note 3 covers the lease liabilities.", footer="Example Holdings {n}") + page(4, "The annual report restates risks."))

        sections = sections_from_pages(lines, item_ranges(lines, pointers={}))

        self.assertIn("Demand for widgets", sections["1A"].text)
        for section in sections.values():
            self.assertNotIn("lease liabilities", section.text)
            self.assertNotIn("annual report restates", section.text)

    def test_a_normal_filing_keeps_its_item_headings(self):
        html = page(1, "Item 1. Business", "Example makes widgets for customers around the world.") + page(2, "Item 1A. Risk Factors", "Demand may fall.")

        sections = sections_from_html(html)

        self.assertIn("Example makes widgets", sections["1"].text)
        self.assertEqual(sections["1"].located_by, "heading")


class ItemFirstIndexTests(unittest.TestCase):
    INDEX = page(
        60, "FORM 10-K CROSS REFERENCE INDEX Page(s)",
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

    def test_an_index_printing_the_item_before_its_pages_gives_the_same_ranges(self):
        lines = paged_lines(INTEGRATED.replace(CROSS_REFERENCE, self.INDEX))
        ranges = item_ranges(lines, pointers={})

        self.assertEqual(ranges["7"], [range(2, 4), range(7, 9)])
        self.assertEqual(ranges["1A"], [range(4, 6)])
        self.assertEqual(ranges["7A"], [range(7, 8)])
        self.assertNotIn("1B", ranges)
        self.assertNotIn("10", ranges)


class ItemFirstIndexSectionsTests(unittest.TestCase):
    def test_index_lines_naming_items_are_not_taken_as_the_items_themselves(self):
        sections = sections_from_html(INTEGRATED.replace(CROSS_REFERENCE, ItemFirstIndexTests.INDEX))

        self.assertIn("Example makes widgets", sections["1"].text)
        self.assertIn("Warranty reserves", sections["7"].text)
        self.assertEqual(sections["7"].located_by, "index")


class NamedIndexTests(unittest.TestCase):
    FINANCIAL_TOC = page(
        10,
        "Financial Table of Contents",
        "Management's Discussion and Analysis of Financial Condition and Results of Operations",
        "Key Financial Results 11",
        "Liquidity and Capital Resources 12",
        "Consolidated Financial Statements",
        "Consolidated Statement of Income 13",
        "Notes to the Consolidated Financial Statements",
        "Note 1 Summary of Significant Accounting Policies 14",
        "Supplemental Information on Oil and Gas Producing Activities - Unaudited 15",
    )
    FILING = (
        page(9, "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations",
             "The index to Management's Discussion and Analysis of Financial Condition and Results of Operations is presented in the Financial Table of Contents.",
             "Item 8. Financial Statements and Supplementary Data",
             "The index to Financial Statements and Supplementary Data is presented in the Financial Table of Contents.",
             "Item 9. Changes in and Disagreements With Accountants on Accounting and Financial Disclosure", "None.")
        + FINANCIAL_TOC
        + page(11, "Key financial results: earnings rose on higher oil prices.")
        + page(12, "Liquidity stayed strong; debt fell.")
        + page(13, "Consolidated Statement of Income", "Sales and other operating revenues rose.")
        + page(14, "Note 1 Summary of Significant Accounting Policies", "Principles of consolidation apply.")
        + page(15, "Supplemental information on reserves.")
        + page(16, "Item 15. Exhibit and Financial Statement Schedules", "Exhibits are listed below.")
    )

    def test_an_item_pointing_to_a_named_index_gets_the_pages_that_index_gives_it(self):
        sections = sections_from_html(self.FILING)

        self.assertIn("earnings rose on higher oil prices", sections["7"].text)
        self.assertIn("debt fell", sections["7"].text)
        self.assertNotIn("Principles of consolidation", sections["7"].text)
        for printed in ("Sales and other operating revenues rose", "Principles of consolidation", "reserves"):
            self.assertIn(printed, sections["8"].text)
        self.assertNotIn("Exhibits are listed", sections["8"].text)
        self.assertEqual(sections["8"].located_by, "index")


def statement_page(number: int, *lines: str) -> str:
    """A page whose table carries primary-statement concepts (an income statement)."""
    facts = ('<table><tr><td>Revenues</td><td><ix:nonFraction name="us-gaap:Revenues">100</ix:nonFraction></td></tr>'
             '<tr><td>Diluted EPS</td><td><ix:nonFraction name="us-gaap:EarningsPerShareDiluted">1.10</ix:nonFraction></td></tr></table>')
    return page(number, *lines, facts)


class TitledPointerTests(unittest.TestCase):
    """Items that point to a quoted section printed outside the numbered items (a financial section, an annex)."""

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
               "Notes to Consolidated Financial Statements", "1. Accounting Policies 36", "2. Earnings Per Share 37",
               "3. Segments 38")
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

    def test_quoted_sections_in_a_part_with_its_own_contents_are_found_by_that_contents(self):
        sections = sections_from_html(self.PART_FILING)

        self.assertIn("Earnings rose", sections["7"].text)
        self.assertIn("Reserves need judgement", sections["7"].text)
        self.assertIn("Oil price moves", sections["7A"].text)
        self.assertNotIn("Oil price moves", sections["7"].text)
        for printed in ("We audited the statements", "Principles of consolidation", "Basic and diluted", "Proved reserves"):
            self.assertIn(printed, sections["8"].text)
        self.assertNotIn("Upstream and downstream", sections["8"].text)  # after Note 2: not pointed to
        self.assertEqual({sections[i].located_by for i in ("7", "7A", "8")}, {"pointer"})

    def test_quoted_captions_without_a_contents_are_found_as_headings_and_item_8_starts_at_the_statements(self):
        sections = sections_from_html(self.CAPTION_FILING)

        self.assertIn("Sales rose", sections["7"].text)
        self.assertIn("Margins widened", sections["7"].text)
        self.assertNotIn("A 10% rate move", sections["7"].text)
        self.assertIn("A 10% rate move", sections["7A"].text)
        self.assertNotIn("Principles of consolidation", sections["7A"].text)
        self.assertIn("Principles of consolidation", sections["8"].text)
        self.assertIn("STATEMENTS OF CONSOLIDATED INCOME", sections["8"].text)

    def test_statements_printed_inside_another_item_leave_item_8_a_plain_pointer(self):
        inside = (page(30, "Item 8. Financial Statements and Supplementary Data",
                       "The information required by this item is set forth in our Consolidated Financial Statements and Notes thereto.",
                       "Item 15. Exhibits and Financial Statement Schedules", "The following financial statements are filed:")
                  + statement_page(31, "CONSOLIDATED STATEMENTS OF INCOME")
                  + page(32, "Item 16. Form 10-K Summary", "None."))
        sections = sections_from_html(inside)

        self.assertEqual(sections["8"].located_by, "heading")

    def test_a_quoted_section_that_cannot_be_found_is_unresolved_and_a_note_pointer_stays_a_pointer(self):
        missing = page(30, "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
                       "Reference is made to the section entitled “Price Exposure” in the Annual Supplement.",
                       "Item 3. Legal Proceedings", "See Note 15, Contingencies, to the Consolidated Financial Statements.",
                       "Item 8. Financial Statements and Supplementary Data", "The information is set forth in Item 15.")
        sections = sections_from_html(missing)

        self.assertEqual(sections["7A"].located_by, "unresolved")
        self.assertEqual(sections["3"].located_by, "heading")
        self.assertEqual(sections["8"].located_by, "heading")


    def test_a_quoted_title_tied_to_a_note_or_an_item_stays_a_pointer(self):
        sections = sections_from_html(self.TIED_FILING)

        self.assertEqual(sections["3"].located_by, "heading")
        self.assertEqual(sections["7A"].located_by, "heading")
        self.assertNotIn("A patent claim", sections["3"].text)
        self.assertNotIn("Swaps hedge", sections["7A"].text)

    def test_only_quoted_titles_not_tied_to_an_item_or_a_note_are_read(self):
        pointer = read_pointer("7A", "See the information under “Management's Discussion and Analysis,” under “Financial "
                                     "Instrument Market Risk Information” and in Note 26, and in Note 4 — “Derivatives.”")

        self.assertEqual(pointer.titles, ("Management's Discussion and Analysis", "Financial Instrument Market Risk Information"))
        self.assertIsNone(read_pointer("3", "The section titled “Legal Proceedings” in Note 16 is incorporated by reference."))


    def test_a_quoted_heading_inside_a_later_item_stays_in_that_item(self):
        sections = sections_from_html(self.INSIDE_AN_ITEM_FILING)

        self.assertEqual(sections["3"].located_by, "heading")
        self.assertNotIn("A patent claim", sections["3"].text)
        self.assertIn("A dividend was declared", sections["8"].text)


if __name__ == "__main__":
    unittest.main()
