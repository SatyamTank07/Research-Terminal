"""Step 16 answer key: the 10-K's items read straight from the original HTML."""

import unittest

from evals.ingestion.html_sections import html_lines, sections_from_lines, words

HTML = """
<html><head><title>10-K</title></head><body>
<div style="display:none"><ix:header>dei 2025 FY hidden facts</ix:header></div>
<table>
  <tr><td>Item 1.</td><td>Business</td><td>3</td></tr>
  <tr><td>Item 1A.</td><td>Risk Factors</td><td>9</td></tr>
  <tr><td>Item 3.</td><td>Legal Proceedings</td><td>20</td></tr>
</table>
<div><span>ITEM 1.</span> <span>BUS</span><span>INESS</span></div>
<div>We make widgets and sell them to retailers in many countries.</div>
<ix:nonNumeric name="us-gaap:Policy"><div>Our customers buy widgets in bulk.</div><div>Prices change yearly.</div></ix:nonNumeric>
<div>Item 1A.</div>
<div>Risk Factors</div>
<div>Demand for widgets may fall. Supply of steel may tighten.</div>
<div>ITEM 3. LEGAL PROCEEDINGS Refer to Note 14 of the Notes to Consolidated Financial Statements.</div>
<p>Cross-references such as Item 7 of this report do not start a section.</p>
</body></html>
"""


class HtmlLinesTests(unittest.TestCase):
    def test_hidden_facts_and_head_are_left_out(self):
        self.assertFalse(any("hidden" in line or line == "10-K" for line in html_lines(HTML)))

    def test_letter_split_spans_join_into_words(self):
        self.assertIn("ITEM 1. BUSINESS", html_lines(HTML))

    def test_a_table_row_is_one_line(self):
        self.assertIn("Item 1A. Risk Factors 9", html_lines(HTML))

    def test_an_inline_wrapper_around_blocks_keeps_their_lines(self):
        lines = html_lines(HTML)

        self.assertIn("Our customers buy widgets in bulk.", lines)
        self.assertIn("Prices change yearly.", lines)


class SectionsTests(unittest.TestCase):
    def setUp(self):
        self.sections = sections_from_lines(html_lines(HTML))

    def test_the_body_section_beats_its_table_of_contents_entry(self):
        business = self.sections["1"]

        self.assertTrue(business.text.startswith("ITEM 1. BUSINESS"))
        self.assertIn("Prices change yearly.", business.text)

    def test_a_title_on_the_next_line_still_opens_the_section(self):
        self.assertIn("Supply of steel may tighten.", self.sections["1A"].text)

    def test_a_section_runs_to_the_next_heading_and_a_cross_reference_is_not_a_heading(self):
        legal = self.sections["3"]

        self.assertIn("Refer to Note 14", legal.text)
        self.assertIn("Cross-references such as Item 7", legal.text)
        self.assertNotIn("7", self.sections)

    def test_words_leave_out_markdown_placeholder_columns(self):
        self.assertEqual(words("| Location | Col_2 | Owned |\n| :--- | :--- |"), ["Location", "Owned"])


if __name__ == "__main__":
    unittest.main()
