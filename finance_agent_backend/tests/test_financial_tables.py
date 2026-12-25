"""Unit tests for the Item 8 statement-table parser (`app/services/financial_tables.py`).

Validates stored compact-grid tables (a real filer's statements and made-up filers' layouts), date headers, clean
rendering round trips and raw ingestion grid rows.
"""

import unittest

from app.services.financial_tables import (
    is_well_formed,
    normalize_label,
    parse_statement_rows,
    parse_statement_table,
    parse_value_token,
    render_clean_statement,
)
from tests.statement_fixtures import TSLA_FY2025_BALANCE_SHEET, TSLA_FY2025_INCOME_STATEMENT


class TestFinancialTableParsing(unittest.TestCase):
    def test_01_value_tokens(self):
        self.assertEqual(parse_value_token("( 5,001 )"), -5001.0)
        self.assertEqual(parse_value_token("—"), 0.0)
        self.assertIsNone(parse_value_token("$"))
        self.assertIsNone(parse_value_token(""))
        self.assertEqual(parse_value_token("$3,794"), 3794.0)
        self.assertEqual(parse_value_token("1.08"), 1.08)

    def test_01b_a_range_is_never_read_as_one_number(self):
        for cell in ("0% - 14%", "1.03%- 2%", "0.000% – 4.850%", "2026 - 2062"):
            with self.subTest(cell=cell):
                self.assertIsNot(type(parse_value_token(cell)), float)
        self.assertEqual(parse_value_token("$(159)"), -159.0)
        self.assertEqual(parse_value_token("21.0%"), 21.0)

    def test_01c_a_dollar_sign_joined_to_a_dash_is_zero(self):
        for cell in ("$—", "$ —", "$–", "$-"):
            with self.subTest(cell=cell):
                self.assertEqual(parse_value_token(cell), 0.0)

    def test_01d_the_first_unit_a_caption_names_sets_the_scale(self):
        def scale(caption):
            md = f"| {caption} | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Net sales | $391,035 | $383,285 |"
            return parse_statement_table(md).scale_divisor

        self.assertEqual(scale("(In millions, except number of shares, which are reflected in thousands, and per-share amounts)"), 1.0)
        self.assertEqual(scale("(in thousands, except per share data)"), 1000.0)
        self.assertEqual(scale("Amounts in millions except per share amounts; shares in thousands"), 1.0)
        self.assertEqual(scale("(in billions)"), 0.001)
        for caption in ("(000's omitted, except per share data)", "($000’s omitted)", "(000s omitted)", "($000 omitted)"):
            with self.subTest(caption=caption):
                self.assertEqual(scale(caption), 1000.0)
        self.assertEqual(scale("(in millions, 000's omitted from share counts)"), 1.0)
        self.assertEqual(scale("Year ended; 5,000 omitted"), 1.0)
        self.assertEqual(scale("Year ended"), 1.0)

    def test_01e_the_unit_is_read_from_the_table_not_from_the_text_before_it(self):
        grid_md = "| (In thousands) | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Net sales | $391,035 | $383,285 |"
        long_intro = ("A" * 197 + ".") + "\n\n" + ("B" * 197 + ".")  # fills the window the unit used to be read in

        def scale(md):
            return parse_statement_table(md).scale_divisor

        self.assertEqual(scale(f"{long_intro}\n\n{grid_md}"), 1000.0)
        self.assertEqual(scale(f"{long_intro}\n\n### Statements of Operations\n\n{grid_md}"), 1000.0)
        # The title names millions; the intro's prose mentions thousands of units.
        self.assertEqual(
            scale("Deliveries rose, with 12 in thousands of vehicles.\n\n### Net sales (in millions)\n\n"
                  "| | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Net sales | $391,035 | $383,285 |"),
            1.0,
        )
        # The table names no unit: the sentence introducing it does.
        self.assertEqual(
            scale("Lease balances were as follows (in thousands):\n\n"
                  "| | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Operating | 391,035 | 383,285 |"),
            1000.0,
        )
        self.assertEqual(scale("Lease balances were as follows:\n\n| | 2031 |\n| :--- | :--- |\n| Operating | 391 |"), 1.0)

    def test_02_stored_income_statement_periods_and_alignment(self):
        grid = parse_statement_table(TSLA_FY2025_INCOME_STATEMENT)
        self.assertEqual(grid.periods, [2025, 2024, 2023])
        self.assertTrue(is_well_formed(grid))
        rows = {}
        for r in grid.value_rows:
            rows.setdefault(r.norm_label, r)  # first occurrence (revenue section, not cost section)
        self.assertEqual(rows["automotive sales"].values, {2025: 65821.0, 2024: 72480.0, 2023: 78509.0})
        self.assertEqual(rows["automotive sales"].section, "revenues")
        self.assertEqual(rows["automotive regulatory credits"].values[2024], 2763.0)
        self.assertEqual(rows["interest expense"].values[2025], -338.0)
        self.assertEqual(rows["restructuring and other"].values[2023], 0.0)

    def test_03_balance_sheet_date_headers(self):
        grid = parse_statement_table(TSLA_FY2025_BALANCE_SHEET)
        self.assertEqual(grid.periods, [2025, 2024])

    def test_04_clean_rendering_round_trip(self):
        grid = parse_statement_table(TSLA_FY2025_INCOME_STATEMENT)
        md = render_clean_statement(grid)
        self.assertIn("| Line item | FY2025 | FY2024 | FY2023 |", md)
        self.assertIn("| Total revenues | 94,827 | 97,690 | 96,773 |", md)
        self.assertIn("| Provision for (benefit from) income taxes | 1,423 | 1,837 | (5,001) |", md)
        self.assertNotIn("Col_", md)
        reparsed = parse_statement_table(md)
        self.assertEqual(reparsed.periods, [2025, 2024, 2023])
        self.assertEqual(
            {r.norm_label: r.values for r in reparsed.value_rows}["total revenues"],
            {2025: 94827.0, 2024: 97690.0, 2023: 96773.0},
        )

    def test_05_raw_grid_rows_like_ingestion(self):
        rows = [
            ["", "2025", "", "2024"],
            ["Total revenues", "$", "100", "$ 90"],
            ["Net income", "(5", ")", "7"],
        ]
        grid = parse_statement_rows(rows)
        self.assertEqual(grid.periods, [2025, 2024])
        vals = {r.norm_label: r.values for r in grid.value_rows}
        self.assertEqual(vals["total revenues"], {2025: 100.0, 2024: 90.0})
        self.assertEqual(vals["net income"], {2025: -5.0, 2024: 7.0})


def _md(*rows: str) -> str:
    """A stored compact-grid table: the first row is the markdown header, then the separator, then the rest."""
    width = rows[0].count("|") - 1
    return "\n".join([rows[0], "|" + " :--- |" * width, *rows[1:]])


def _values(grid):
    return {r.norm_label: r.values for r in grid.value_rows}


class TestLabelCleanUp(unittest.TestCase):
    """Annotations printed on a line item are not part of its name."""

    def test_note_references_are_dropped(self):
        self.assertEqual(normalize_label("Cash and cash equivalents (Notes 1 and 2)"), "cash and cash equivalents")
        self.assertEqual(normalize_label("Provision for taxes on income (Note 8)"), "provision for taxes on income")
        self.assertEqual(normalize_label("Goodwill (Notes 3, 5 and 12)"), "goodwill")

    def test_an_allowance_clause_is_dropped(self):
        self.assertEqual(
            normalize_label("Trade receivables, net of allowances for doubtful accounts of $16 and of $23 , respectively"),
            "trade receivables",
        )
        self.assertEqual(normalize_label("Receivables, less allowance for credit losses of $5"), "receivables")

    def test_numbers_inside_a_caption_stay(self):
        caption = "Common stock, $0.01 par value; 3,751 and 3,216 shares issued and outstanding"
        self.assertEqual(normalize_label(caption), caption.lower())


class TestColumnAwareReading(unittest.TestCase):
    """Each value is read from its year's column: years and value columns are paired by order (made-up filers)."""

    def test_a_note_reference_column_is_never_a_year(self):
        grid = parse_statement_table(_md(
            "| (millions of dollars) | Note Reference Number | 2031 | 2030 | 2029 |",
            "| Sales | 3 | 323,905 | 339,247 | 334,697 |",
            "| Other income |  | 3,269 | 4,144 | 3,500 |",
            "| Income tax expense | 15 | 11,504 | 13,810 | 15,429 |",
        ))
        self.assertEqual(grid.periods, [2031, 2030, 2029])
        self.assertEqual(_values(grid)["income tax expense"], {2031: 11504.0, 2030: 13810.0, 2029: 15429.0})
        self.assertEqual(grid.value_rows[0].tokens, [323905.0, 339247.0, 334697.0])
        self.assertTrue(is_well_formed(grid))

    def test_an_unlabelled_note_column_left_of_the_years_gets_no_year(self):
        grid = parse_statement_table(_md(
            "|  |  | 2031 | 2030 |",
            "| Sales | 7 | 100 | 90 |",
            "| Cost of sales |  | 50 | 40 |",
        ))
        self.assertEqual(_values(grid)["sales"], {2031: 100.0, 2030: 90.0})

    def test_change_and_percent_columns_are_skipped(self):
        grid = parse_statement_table(_md(
            "|  | 2031 | Change | 2030 | Change | 2029 |",
            "| Northern region | $178,353 | 7% | $167,045 | 3% | $162,560 |",
            "| Southern region | 101,328 | (1)% | 102,300 | 4% | 98,410 |",
        ))
        self.assertEqual(grid.periods, [2031, 2030, 2029])
        self.assertEqual(_values(grid)["southern region"], {2031: 101328.0, 2030: 102300.0, 2029: 98410.0})
        self.assertTrue(all(r.complete for r in grid.value_rows))

    def test_a_percent_column_under_each_year_is_never_the_amount(self):
        # A second header row names an amount and a percent-of-sales column under each year.
        grid = parse_statement_table(_md(
            "|  | January 30, 2032 |  | January 31, 2031 |  |",
            "| Current Earnings | Amount | % Sales | Amount | % Sales |",
            "| Net sales | $86,286 | 100.00% | $83,674 | 100.00% |",
            "| Operating income | 10,153 | 11.77 | 10,466 | 12.51 |",
        ))
        self.assertEqual(grid.periods, [2032, 2031])
        self.assertEqual(_values(grid)["operating income"], {2032: 10153.0, 2031: 10466.0})
        self.assertEqual(grid.value_rows[0].tokens, [86286.0, 83674.0])

    def test_a_blank_cell_stays_blank_and_never_takes_a_neighbour(self):
        grid = parse_statement_table(_md(
            "|  | 2031 | 2030 | 2029 |",
            "| Revenue | 500 | 450 | 400 |",
            "| Goodwill impairment |  | 25 |  |",
            "| Restructuring | $— | 12 | ( 7 ) |",
        ))
        rows = {r.norm_label: r for r in grid.value_rows}
        self.assertEqual(rows["goodwill impairment"].values, {2030: 25.0})
        self.assertFalse(rows["goodwill impairment"].complete)
        self.assertEqual(rows["restructuring"].values, {2031: 0.0, 2030: 12.0, 2029: -7.0})

    def test_a_year_row_printed_without_its_label_cell_is_read_over_its_values(self):
        # The year row has no label cell, so every year is stored one column left of its numbers.
        grid = parse_statement_table(_md(
            "|  | Home plans |  | Foreign plans |  |",
            "| 2031 | 2030 | 2031 | 2030 |  |",
            "| Service cost | 517 | 499 | 324 | 338 |",
            "| Interest cost | 677 | 671 | 842 | 823 |",
        ))
        self.assertEqual(grid.periods, [2031, 2030])
        self.assertEqual(_values(grid)["service cost"], {2031: 517.0, 2030: 499.0})

    def test_years_spanning_two_value_columns_each_are_read_by_group(self):
        # An equity statement: each year covers a shares column and a dollars column.
        grid = parse_statement_table(_md(
            "| 2031 |  |  |  | 2030 |  |  |",
            "| Stock compensation expense |  | 206 |  |  | 194 |  |",
            "| Ending balance | ( 322.3 ) | ( 43,029 ) |  | ( 307.8 ) | ( 39,378 ) |  |",
        ))
        rows = {r.norm_label: r for r in grid.value_rows}
        self.assertEqual(rows["stock compensation expense"].values, {2031: 206.0, 2030: 194.0})
        # Two numbers under one year: no guess is made, the numbers stay in the row's tokens.
        self.assertEqual(rows["ending balance"].values, {})
        self.assertEqual(rows["ending balance"].tokens, [-322.3, -43029.0, -307.8, -39378.0])

    def test_a_parenthesized_number_stored_one_column_off_still_reads_under_its_year(self):
        # How the grid stores a year spanning "$" + number and "(338" + ")": the two shapes land in neighbouring columns.
        grid = parse_statement_table(_md(
            "|  |  | 2031 |  | 2030 |",
            "| Total revenues |  | $94,827 |  | $97,690 |",
            "| Interest expense | (338) |  | (350) |  |",
        ))
        self.assertEqual(_values(grid)["total revenues"], {2031: 94827.0, 2030: 97690.0})
        self.assertEqual(_values(grid)["interest expense"], {2031: -338.0, 2030: -350.0})

    def test_oldest_year_first_is_read_by_column(self):
        grid = parse_statement_table(_md(
            "|  | 2029 | 2030 | 2031 |",
            "| Net sales | 80 | 90 | 100 |",
        ))
        self.assertEqual(_values(grid)["net sales"], {2029: 80.0, 2030: 90.0, 2031: 100.0})

    def test_a_two_row_header_and_date_captions(self):
        grid = parse_statement_table(_md(
            "|  | Year Ended |  |",
            "|  | December 31, 2031 | December 31, 2030 |",
            "| Cash and cash equivalents | $1,250 | $980 |",
        ))
        self.assertEqual(grid.periods, [2031, 2030])
        self.assertEqual(_values(grid)["cash and cash equivalents"], {2031: 1250.0, 2030: 980.0})

    def test_a_left_shifted_year_row_with_a_stray_column_never_pairs_a_value_with_the_next_year(self):
        # The year row has no label cell and one row prints a fourth number: the numbers no longer pair evenly.
        grid = parse_statement_table(_md(
            "| 2031 | 2030 | 2029 |  |",
            "| Net sales | 1,000 | 900 | 800 |",
            "| Cost of sales | 600 | 550 | 500 |",
            "| Other, net | 5 | 4 | 3 | 2 |",
        ))
        values = _values(grid)
        self.assertEqual(values["net sales"], {2031: 1000.0, 2030: 900.0, 2029: 800.0})
        self.assertEqual(values["other, net"], {2031: 5.0, 2030: 4.0, 2029: 3.0})

    def test_an_increase_decrease_column_headed_above_the_years_is_never_a_year(self):
        grid = parse_statement_table(_md(
            "|  |  |  |  | Increase (Decrease) |",
            "|  | 2031 | 2030 | 2029 |  |",
            "| Revenue | 500 | 450 | 400 | 50 |",
            "| Licensing | 30 | 20 |  | 10 |",
        ))
        self.assertEqual(_values(grid)["licensing"], {2031: 30.0, 2030: 20.0})
        self.assertEqual(grid.value_rows[0].tokens, [500.0, 450.0, 400.0])

    def test_an_unheaded_column_right_of_the_years_takes_no_year(self):
        # A variance column printed without a header: with no year over it, it is never read as the last year.
        grid = parse_statement_table(_md(
            "|  | 2031 | 2030 | 2029 |  |",
            "| Revenue | 500 | 450 | 400 | 50 |",
            "| Licensing | 30 | 20 |  | 10 |",
        ))
        self.assertEqual(_values(grid)["revenue"], {2031: 500.0, 2030: 450.0, 2029: 400.0})
        self.assertEqual(_values(grid)["licensing"], {2031: 30.0, 2030: 20.0})

    def test_an_interim_period_column_is_never_read_as_the_year(self):
        for caption in ("Fourth Quarter 2031", "Three Months Ended December 31, 2031", "Q4 2031",
                        "Thirteen Weeks Ended January 3, 2032", "Six-Month Period Ended June 30, 2031"):
            with self.subTest(caption=caption):
                grid = parse_statement_table(_md(f"|  | {caption} |", "| Interest expense | 28 |"))
                self.assertFalse(_values(grid).get("interest expense"))
        for caption, year in (("December 31, 2031", 2031), ("Year Ended June 30, 2031", 2031),
                              ("Fiscal Year Ended January 30, 2032", 2032), ("Fiscal 2031", 2031),
                              ("Twelve Months Ended December 31, 2031", 2031)):
            with self.subTest(caption=caption):
                grid = parse_statement_table(_md(f"|  | {caption} |", "| Interest expense | 106 |"))
                self.assertEqual(grid.value_rows[0].values, {year: 106.0})

    def test_quarter_columns_are_never_read_as_the_year_and_a_total_column_is(self):
        quarters = "First Quarter 2031 | Second Quarter 2031 | Third Quarter 2031 | Fourth Quarter 2031"
        grid = parse_statement_table(_md(f"|  | {quarters} |", "| Interest expense | 25 | 26 | 27 | 28 |"))
        self.assertFalse(_values(grid).get("interest expense"))
        grid = parse_statement_table(_md(f"|  | {quarters} | Total 2031 |", "| Interest expense | 25 | 26 | 27 | 28 | 106 |"))
        self.assertEqual(grid.value_rows[0].values, {2031: 106.0})

    def test_an_interim_block_named_above_repeated_years_leaves_every_year_unread(self):
        # "Three Months Ended" and "Year Ended" each head a block of the same dates: the blocks cannot be told apart.
        grid = parse_statement_table(_md(
            "|  | Three Months Ended |  | Year Ended |  |",
            "|  | December 31, 2031 | December 31, 2030 | December 31, 2031 | December 31, 2030 |",
            "| Net sales | 30 | 28 | 110 | 100 |",
        ))
        self.assertFalse(_values(grid).get("net sales"))
        self.assertTrue(grid.repeated_years)

    def test_a_year_printed_in_two_column_blocks_is_flagged(self):
        blocks = parse_statement_table(_md(
            "|  | Home plans |  | Foreign plans |  |",
            "|  | 2031 | 2030 | 2031 | 2030 |",
            "| Service cost | 517 | 499 | 324 | 338 |",
        ))
        self.assertTrue(blocks.repeated_years)
        self.assertEqual(_values(blocks)["service cost"], {2031: 517.0, 2030: 499.0})  # the first block, as before
        plain = parse_statement_table(_md("|  | 2031 | 2030 |", "| Net sales | 100 | 90 |"))
        self.assertFalse(plain.repeated_years)
        self.assertFalse(parse_statement_table("").repeated_years)

    def test_a_note_without_year_columns_keeps_its_numbers_and_invents_no_period(self):
        grid = parse_statement_table(_md(
            "|  | Current | Long-Term | Total |",
            "| Term loan | 50 | 450 | 500 |",
        ))
        self.assertEqual(grid.periods, [])
        self.assertEqual(grid.value_rows[0].values, {})
        self.assertEqual(grid.value_rows[0].tokens, [50.0, 450.0, 500.0])


class TestChunksHoldingSeveralTables(unittest.TestCase):
    """A statement split by a page break is stored as one chunk holding each half's table (made-up filers)."""

    FIRST_HALF = _md(
        "| 2031 |  | 2030 |  |",
        "|  | (Dollars in millions) |  |  |",
        "| Net cash provided by operating activities | 6,408 |  | 6,097 |",
        "| Capital expenditures | ( 986 ) |  | ( 871 ) |",
    )

    def test_each_half_is_read_with_its_own_year_header(self):
        second_half = _md(
            "|  | 2031 | 2030 |",
            "| Cash dividends paid | ( 2,976 ) | ( 2,902 ) |",
            "| Net cash used for financing activities | ( 1,953 ) | 6,839 |",
        )
        grid = parse_statement_table(
            f"STATEMENT OF CASH FLOWS\n\n### Years Ended December 31,\n\n{self.FIRST_HALF}\n\n"
            f"### Years Ended December 31,\n\n{second_half}"
        )
        self.assertEqual(grid.periods, [2031, 2030])
        values = _values(grid)
        self.assertEqual(values["capital expenditures"], {2031: -986.0, 2030: -871.0})
        self.assertEqual(values["cash dividends paid"], {2031: -2976.0, 2030: -2902.0})
        self.assertNotIn("", values)  # the second header row is never read as a body row
        indexes = [r.index for r in grid.rows]
        self.assertEqual(indexes, sorted(indexes))  # statement order runs on across the halves

    def test_a_continuation_without_a_header_uses_the_previous_columns_when_it_has_as_many(self):
        continuation = _md(
            "| Cash dividends paid | ( 2,976 ) |  | ( 2,902 ) |",
            "| Repurchases of common stock | ( 3,804 ) |  | ( 1,655 ) |",
        )
        grid = parse_statement_table(f"{self.FIRST_HALF}\n\n{continuation}")
        self.assertEqual(_values(grid)["repurchases of common stock"], {2031: -3804.0, 2030: -1655.0})

    def test_a_continuation_with_another_width_and_no_header_is_skipped(self):
        continuation = _md(
            "| Cash dividends paid | ( 2,976 ) | ( 2,902 ) |",
        )
        with self.assertLogs("finance_agent.financial_tables", level="WARNING"):
            grid = parse_statement_table(f"{self.FIRST_HALF}\n\n{continuation}")
        self.assertNotIn("cash dividends paid", _values(grid))
        self.assertIn("capital expenditures", _values(grid))

    def test_a_title_only_table_names_the_statement(self):
        title_table = _md("| CONSOLIDATED STATEMENTS OF CASH FLOWS |")
        grid = parse_statement_table(f"{title_table}\n\n{self.FIRST_HALF}")
        self.assertEqual(grid.title, "CONSOLIDATED STATEMENTS OF CASH FLOWS")
        self.assertEqual(grid.periods, [2031, 2030])
        self.assertNotIn("consolidated statements of cash flows", _values(grid))

    def test_a_lone_page_number_or_dollar_sign_table_before_the_statement_is_noise(self):
        for noise in ("| 52 |", "| $ |"):
            with self.subTest(noise=noise):
                grid = parse_statement_table(f"{_md(noise)}\n\n{self.FIRST_HALF}")
                self.assertEqual(grid.periods, [2031, 2030])
                self.assertEqual(_values(grid)["capital expenditures"], {2031: -986.0, 2030: -871.0})
                self.assertIsNone(grid.title)

    def test_a_caption_table_of_three_words_before_the_statement_names_it(self):
        caption = _md("| Consolidated | Statements | of Cash Flows |")
        grid = parse_statement_table(f"{caption}\n\n{self.FIRST_HALF}")
        self.assertEqual(grid.periods, [2031, 2030])
        self.assertEqual(grid.title, "Consolidated Statements of Cash Flows")
        self.assertEqual(_values(grid)["capital expenditures"], {2031: -986.0, 2030: -871.0})

    def test_a_headerless_table_before_the_statement_does_not_hide_it(self):
        stray = _md("| Net sales | 100 |", "| Cost of sales | 60 |")
        grid = parse_statement_table(f"{stray}\n\n{self.FIRST_HALF}")
        self.assertEqual(grid.periods, [2031, 2030])
        self.assertNotIn("net sales", _values(grid))
        self.assertEqual(_values(grid)["capital expenditures"], {2031: -986.0, 2030: -871.0})

    def test_a_chunk_of_only_a_page_number_has_no_periods(self):
        grid = parse_statement_table(_md("| 52 |"))
        self.assertEqual(grid.periods, [])
        self.assertEqual(grid.rows, [])

    def test_the_unit_in_the_sentence_before_the_first_table_still_scales_it(self):
        grid = parse_statement_table(
            "Cash flows were as follows (in thousands):\n\n"
            + _md("|  | 2031 | 2030 |", "| Net cash provided by operating activities | 6,408 | 6,097 |")
        )
        self.assertEqual(grid.scale_divisor, 1000.0)


if __name__ == "__main__":
    unittest.main()
