"""Items placed by the filing's own index and its printed page numbers (integrated-report layouts)."""

import unittest

from evals.ingestion.html_pages import PagedLine, item_ranges, page_number, paged_lines, sections_from_pages
from evals.ingestion.html_sections import sections_from_html

BREAK = '<div style="page-break-after:always"></div>'


def page(number: int, *lines: str, footer: str = "{n} Example Holdings Inc.") -> str:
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


if __name__ == "__main__":
    unittest.main()
