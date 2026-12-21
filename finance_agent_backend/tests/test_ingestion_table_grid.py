"""An HTML table is stored as a compact copy of its grid: every cell's printed text, in its own column."""

import unittest

from bs4 import BeautifulSoup

from app.services.ingestion.table_grid import compact_grid


def grid(html: str):
    return compact_grid(BeautifulSoup(f"<table>{html}</table>", "html.parser").find("table"))


def row(*cells: str) -> str:
    return "<tr>" + "".join(c if c.startswith("<td") else f"<td>{c}</td>" for c in cells) + "</tr>"


class CompactGridTests(unittest.TestCase):
    def test_numbers_keep_their_printed_digits(self):
        self.assertEqual(
            grid(row("Dividends declared per share", "$", "0.7467", "$", "0.7333") + row("Revenue", "", "486.7", "", "0")),
            [["Dividends declared per share", "$0.7467", "$0.7333"], ["Revenue", "486.7", "0"]],
        )

    def test_a_label_in_the_second_cell_is_kept(self):
        self.assertEqual(
            grid(row("", "Sales and other operating revenues", "196,913", "235,717")
                 + row("", "Income from equity affiliates", "5,131", "8,585")),
            [["Sales and other operating revenues", "196,913", "235,717"], ["Income from equity affiliates", "5,131", "8,585"]],
        )

    def test_every_text_cell_is_kept(self):
        self.assertEqual(
            grid(row("Operating leases", "Other non-current assets", "10,234", "9,876")
                 + row("Marketing-related", "24 years", "5 years", "1,200")),
            [["Operating leases", "Other non-current assets", "10,234", "9,876"],
             ["Marketing-related", "24 years", "5 years", "1,200"]],
        )

    def test_split_dollar_and_parenthesis_cells_join_their_number(self):
        self.assertEqual(
            grid(row("Other income (expense)", "$", "(159", ")", "$", "42", "") + row("Tax rate", "", "21.0", "%", "", "19.5", "%")),
            [["Other income (expense)", "$(159)", "$42"], ["Tax rate", "21.0%", "19.5%"]],
        )

    def test_a_negative_printed_one_column_early_lines_up_with_the_other_values(self):
        self.assertEqual(
            grid(row("Total revenues", "$", "94,827", "", "$", "97,690")
                 + row("Interest expense", "(338", ")", "", "(350", ")")
                 + row("Net income", "$", "3,855", "", "$", "7,153")),
            [["Total revenues", "$94,827", "$97,690"], ["Interest expense", "(338)", "(350)"],
             ["Net income", "$3,855", "$7,153"]],
        )

    def test_a_negative_with_its_closing_parenthesis_in_its_own_column_stays_under_its_values(self):
        self.assertEqual(
            grid(row("Total revenues", "$", "94,827", "", "", "$", "97,690", "")
                 + row("Interest expense", "", "(338", ")", "", "", "(350", ")")),
            [["Total revenues", "$94,827", "$97,690"], ["Interest expense", "(338)", "(350)"]],
        )

    def test_a_year_header_spanning_its_value_cells_sits_over_its_values(self):
        header = row("", '<td colspan="3">2025</td>', '<td colspan="3">2024</td>')
        body = row("Net sales", "$", "1,234", "", "$", "1,000", "")
        self.assertEqual(grid(header + body), [["", "2025", "2024"], ["Net sales", "$1,234", "$1,000"]])

    def test_a_year_spanning_wider_than_its_spanned_values_sits_over_them(self):
        # no cell of width one to vote: every number spans two columns, each year spans three
        header = row("", '<td colspan="3">2025</td>', '<td colspan="3">2024</td>')
        body = row("Revenue", "", '<td colspan="2">$1,000</td>', "", '<td colspan="2">$900</td>')
        self.assertEqual(grid(header + body), [["", "2025", "2024"], ["Revenue", "$1,000", "$900"]])

    def test_spanned_values_and_a_padding_cell_stay_under_their_year(self):
        header = row("", '<td colspan="2">2025</td>', '<td colspan="2">2024</td>')
        body = row("Revenue", '<td colspan="2">$1,000</td>', "", '<td colspan="2">$900</td>', "")
        self.assertEqual(grid(header + body), [["", "2025", "2024"], ["Revenue", "$1,000", "$900"]])

    def test_a_year_and_values_spanning_the_same_columns_stay_together(self):
        header = row("", '<td colspan="2">2025</td>', '<td colspan="2">2024</td>')
        body = row("Revenue", '<td colspan="2">$1,000</td>', '<td colspan="2">$900</td>')
        self.assertEqual(grid(header + body), [["", "2025", "2024"], ["Revenue", "$1,000", "$900"]])

    def test_a_year_over_a_dollar_cell_and_its_number_sits_over_the_number(self):
        header = row("", '<td colspan="2">2025</td>', '<td colspan="2">2024</td>')
        body = row("Revenue", "$", "1,000", "$", "900") + row("Cost", "", "(400)", "", "(350)")
        self.assertEqual(grid(header + body), [["", "2025", "2024"], ["Revenue", "$1,000", "$900"], ["Cost", "(400)", "(350)"]])

    def test_a_missing_value_stays_blank_under_its_own_year(self):
        header = row("", "2026", "2025", "2024")
        self.assertEqual(
            grid(header + row("2.625% Notes due 2025", "", "750", "750") + row("Total debt", "4,000", "4,750", "5,000")),
            [["", "2026", "2025", "2024"], ["2.625% Notes due 2025", "", "750", "750"], ["Total debt", "4,000", "4,750", "5,000"]],
        )

    def test_a_leading_amount_stays_a_value(self):
        header = row("Maturity", "Amount", "Rate")
        self.assertEqual(
            grid(header + row("2027", "$2,000", "4.65%")),
            [["Maturity", "Amount", "Rate"], ["2027", "$2,000", "4.65%"]],
        )

    def test_ranges_and_text_values_are_kept_as_printed(self):
        self.assertEqual(
            grid(row("Fixed-rate notes", "0.000% – 4.850%", "2026 – 2062") + row("Range of risk-free rates", "1.03%- 2%", "")
                 + row("Expected term", "11.3 years", "")),
            [["Fixed-rate notes", "0.000% – 4.850%", "2026 – 2062"], ["Range of risk-free rates", "1.03%- 2%", ""],
             ["Expected term", "11.3 years", ""]],
        )

    def test_a_header_over_two_rows_keeps_both_rows(self):
        self.assertEqual(
            grid(row("", '<td colspan="2">Fair Value</td>') + row("", "Level 1", "Level 2") + row("Money market funds", "1,000", "")),
            [["", "Fair Value", ""], ["", "Level 1", "Level 2"], ["Money market funds", "1,000", ""]],
        )

    def test_empty_rows_and_columns_are_dropped(self):
        self.assertEqual(
            grid(row("", "", "", "") + row("Net income", "", "12", "") + row("", "", "", "")),
            [["Net income", "12"]],
        )


if __name__ == "__main__":
    unittest.main()
