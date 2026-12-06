"""Step 18: every tagged number stored with its sign, in its row and column, and every row with all its text cells."""

import re
import unittest

from evals.ingestion.html_tables import find_tables
from evals.ingestion.stored import StoredTable
from evals.ingestion.table_values import check_table_values


def _fact(value):
    return f'<ix:nonFraction name="us-gaap:A" contextRef="c1">{value}</ix:nonFraction>'


def _html(*rows):
    """One HTML table; each row is its cells, "#n" in a cell being the tagged number n."""
    body = "".join(
        "<tr>" + "".join(f"<td>{re.sub(r'#([0-9][0-9,.]*)', lambda m: _fact(m.group(1)), c)}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return find_tables(f"<table>{body}</table>")


def _clean(*rows, years=("2025", "2024")):
    lines = ["| Line item | " + " | ".join(years) + " |", "| :--- | " + " | ".join("---:" for _ in years) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _raw(*rows):
    width = max(len(row) for row in rows)
    lines = ["| " + " | ".join(f"Col_{i + 1}" for i in range(width)) + " |", "| " + " | ".join(":---" for _ in range(width)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _grid(*rows):
    """A compact-grid chunk (ingestion's table_grid): its first row is the markdown header."""
    width = max(len(row) for row in rows)
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(":---" for _ in range(width)) + " |"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows[1:]])


def _chunk(content, chunk_id="c1", item="Item 8", grid=False):
    return StoredTable(chunk_id, item, content, grid)


def _check(tables, *chunks):
    results, wrong = check_table_values(tables, list(chunks))
    return {r.check: r for r in results}, wrong


def _reasons(wrong):
    return {(w.row, w.reason) for w in wrong}


INCOME = _html(["Revenue", "$", "#1,000", "$", "#900"], ["Cost", "(", "#400", ")", "(", "#350", ")"],
               ["Net income", "$", "#600", "$", "#550"])


class StoredRightTests(unittest.TestCase):
    def test_a_clean_table_with_every_number_signed_and_placed_passes_all_three(self):
        chunk = _chunk(_clean(["Revenue", "1,000", "900"], ["Cost", "(400)", "(350)"], ["Net income", "600", "550"]))

        results, wrong = _check(INCOME, chunk)

        self.assertEqual([results[c].shown for c in ("table_values", "table_cells", "table_labels")], ["100.0%"] * 3)
        self.assertEqual(wrong, [])

    def test_a_raw_grid_is_checked_cell_by_cell(self):
        chunk = _chunk(_raw(["Revenue", "$", "1,000", "$", "900"], ["Cost", "(", "(400", ")", "(", "(350", ")"],
                            ["Net income", "$", "600", "$", "550"]))

        results, wrong = _check(INCOME, chunk)

        self.assertTrue(all(r.passed for r in results.values()), wrong)

    def test_a_row_shifted_by_a_dollar_cell_still_snaps_to_its_column(self):
        tables = _html(["Revenue", "$", "#1,000", "$", "#900"], ["Cost", "", "#400", "", "#350"],
                       ["Beginning balance", "#70", "", "", "#60"])
        chunk = _chunk(_clean(["Revenue", "1,000", "900"], ["Cost", "400", "350"], ["Beginning balance", "70", "60"]))

        results, _ = _check(tables, chunk)

        self.assertTrue(results["table_cells"].passed)

    def test_a_table_stored_twice_is_graded_against_its_better_copy(self):
        misaligned = _chunk(_raw(["Revenue", "$", "1,000", "—", "%", "$", "900"]), "copy")
        aligned = _chunk(_raw(["Revenue", "$", "1,000", "$", "900"]), "own")
        tables = _html(["Revenue", "$", "#1,000", "$", "#900"])

        results, _ = _check(tables, misaligned, aligned)

        self.assertTrue(results["table_cells"].passed)


class GridTests(unittest.TestCase):
    """A compact grid keeps every printed cell in its own column, joined "$" / ")" cells and empty columns aside."""

    def test_a_grid_with_every_number_in_its_column_passes_all_three(self):
        chunk = _chunk(_grid(["Revenue", "$1,000", "$900"], ["Cost", "(400)", "(350)"], ["Net income", "$600", "$550"]), grid=True)

        results, wrong = _check(INCOME, chunk)

        self.assertEqual([results[c].shown for c in ("table_values", "table_cells", "table_labels")], ["100.0%"] * 3)
        self.assertEqual(wrong, [])

    def test_a_number_out_of_the_column_its_html_column_lands_in_is_a_wrong_cell(self):
        tables = _html(["Notes due 2027", "#100", "#90"], ["Notes due 2026", "#200", "#180"], ["Notes due 2025", "—", "#750"])
        chunk = _chunk(_grid(["Notes due 2027", "100", "90"], ["Notes due 2026", "200", "180"], ["Notes due 2025", "750", ""]), grid=True)

        results, wrong = _check(tables, chunk)

        self.assertEqual(results["table_values"].shown, "100.0%")
        self.assertFalse(results["table_cells"].passed)
        self.assertEqual({r for r in _reasons(wrong) if r[1] == "WRONG CELL"}, {("Notes due 2025", "WRONG CELL")})

    def test_a_label_in_the_second_html_cell_is_found(self):
        tables = _html(["", "Sales", "#196,913", "#235,717"], ["", "Equity income", "#5,131", "#8,585"])
        chunk = _chunk(_grid(["Sales", "196,913", "235,717"], ["Equity income", "5,131", "8,585"]), grid=True)

        results, wrong = _check(tables, chunk)

        self.assertTrue(all(r.passed for r in results.values()), wrong)


class GridHeaderTests(unittest.TestCase):
    """A number must sit in the stored column of the period header the HTML prints above it."""

    HTML = find_tables(
        "<table>"
        '<tr><td></td><td colspan="2">2025</td><td colspan="2">2024</td></tr>'
        f"<tr><td>Revenue</td><td>$</td><td>{_fact('1,000')}</td><td>$</td><td>{_fact('900')}</td></tr>"
        f"<tr><td>Cost</td><td></td><td>{_fact('400')}</td><td></td><td>{_fact('350')}</td></tr>"
        "</table>"
    )

    def test_values_in_the_columns_of_their_headers_pass(self):
        chunk = _chunk(_grid(["", "2025", "2024"], ["Revenue", "$1,000", "$900"], ["Cost", "400", "350"]), grid=True)

        results, wrong = _check(self.HTML, chunk)

        self.assertTrue(all(r.passed for r in results.values()), wrong)

    def test_a_whole_column_shifted_against_its_header_is_a_wrong_cell(self):
        # every value sits one column right of its year: the majority of each HTML column agrees with itself
        chunk = _chunk(_grid(["", "2025", "", "2024", ""], ["Revenue", "", "$1,000", "", "$900"], ["Cost", "", "400", "", "350"]),
                       grid=True)

        results, wrong = _check(self.HTML, chunk)

        self.assertEqual(results["table_values"].shown, "100.0%")
        self.assertFalse(results["table_cells"].passed)
        self.assertEqual({w.reason for w in wrong}, {"WRONG CELL"})

    def test_a_table_without_a_period_header_is_graded_by_columns_alone(self):
        tables = _html(["Revenue", "#1,000", "#900"], ["Cost", "#400", "#350"])
        chunk = _chunk(_grid(["Revenue", "", "1,000", "900"], ["Cost", "", "400", "350"]), grid=True)

        results, wrong = _check(tables, chunk)

        self.assertTrue(all(r.passed for r in results.values()), wrong)


    def test_a_year_in_the_label_column_is_no_period_header(self):
        # the filer printed the header row without its label cell, so the stored grid shows "2025" in the label column
        chunk = _chunk(_grid(["2025", "", "2024"], ["Revenue", "$1,000", "$900"], ["Cost", "400", "350"]), grid=True)

        results, wrong = _check(self.HTML, chunk)

        self.assertTrue(results["table_cells"].passed, wrong)

class UnlabelledRowTests(unittest.TestCase):
    def test_a_total_row_without_a_label_is_found_by_its_first_number_not_its_dollar_cell(self):
        tables = _html(["Intangible assets", "$", "#7,439", "$", "#8,034"], ["", "$", "#7,439", "$", "#8,034"])
        chunk = _chunk(_grid(["Intangible assets", "$7,439", "$8,034"], ["", "$7,439", "$8,034"]), grid=True)

        results, wrong = _check(tables, chunk)

        self.assertTrue(all(r.passed for r in results.values()), wrong)


class WrongNumberTests(unittest.TestCase):
    def test_a_value_moved_into_the_wrong_year_is_a_wrong_cell(self):
        tables = _html(["Notes due 2026", "#500", "#500"], ["Notes due 2025", "—", "#750"])
        chunk = _chunk(_clean(["Notes due 2026", "500", "500"], ["Notes due 2025", "750", ""]))

        results, wrong = _check(tables, chunk)

        self.assertEqual(results["table_values"].shown, "100.0%")
        self.assertFalse(results["table_cells"].passed)
        self.assertIn(("Notes due 2025", "WRONG CELL"), _reasons(wrong))

    def test_blank_stored_labels_lose_the_rows(self):
        chunk = _chunk(_clean(["", "1,000", "900"], ["", "(400)", "(350)"], ["", "600", "550"]))

        results, wrong = _check(INCOME, chunk)

        self.assertEqual(results["table_values"].shown, "100.0%")
        self.assertEqual((results["table_cells"].shown, results["table_labels"].shown), ("0.0%", "0.0%"))
        self.assertIn(("Revenue", "ROW LOST"), _reasons(wrong))

    def test_a_dropped_second_text_column_fails_labels_only(self):
        tables = _html(["ROU assets", "Other noncurrent assets", "#2,289", "#2,924"])
        chunk = _chunk(_clean(["ROU assets", "2,289", "2,924"]))

        results, wrong = _check(tables, chunk)

        self.assertEqual((results["table_cells"].passed, results["table_labels"].passed), (True, False))
        self.assertEqual(_reasons(wrong), {("ROU assets | Other noncurrent assets", "TEXT LOST")})

    def test_a_number_rounded_to_two_decimals_is_rounded(self):
        tables = _html(["Dividends per share", "#0.7467", "#0.83"])
        chunk = _chunk(_clean(["Dividends per share", "0.75", "0.83"]))

        results, wrong = _check(tables, chunk)

        self.assertFalse(results["table_values"].passed)
        self.assertIn(("Dividends per share", "ROUNDED"), _reasons(wrong))

    def test_a_lost_minus_is_a_sign_error(self):
        tables = _html(["Cost", "(", "#400", ")", "#350"])
        chunk = _chunk(_clean(["Cost", "400", "350"]))

        _, wrong = _check(tables, chunk)

        self.assertIn(("Cost", "SIGN"), _reasons(wrong))

    def test_a_caption_number_dropped_from_the_label_is_lost(self):
        tables = _html(["Common stock, $#0.00001 par value", "#83,276"])
        chunk = _chunk(_clean(["Common stock", "83,276", ""]))

        _, wrong = _check(tables, chunk)

        self.assertIn("CAPTION", {w.reason for w in wrong})

    def test_a_table_no_chunk_holds_is_not_stored(self):
        results, wrong = _check(INCOME, _chunk(_clean(["Other", "7", "8"])))

        self.assertEqual(results["table_values"].shown, "0.0%")
        self.assertEqual({w.reason for w in wrong}, {"NOT STORED"})


class ScoreTests(unittest.TestCase):
    def test_the_bar_is_99_percent_and_never_rounds_up_to_it(self):
        rows = [[f"Line {i}", f"#{i + 100}"] for i in range(97)] + [["Lost a", "#1"], ["Lost b", "#2"]]
        tables = _html(*rows)
        chunk = _chunk(_clean(*[[f"Line {i}", f"{i + 100}"] for i in range(97)], years=("2025",)))

        results, _ = _check(tables, chunk)

        self.assertEqual((results["table_values"].passed, results["table_values"].shown), (False, "97.9%"))

    def test_no_tagged_table_in_the_html_is_unverified_neither_pass_nor_fail(self):
        results, wrong = _check([], _chunk(_clean(["Revenue", "1", "2"])))

        self.assertTrue(all(r.passed is None and r.shown == "UNVERIFIED" for r in results.values()))
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
