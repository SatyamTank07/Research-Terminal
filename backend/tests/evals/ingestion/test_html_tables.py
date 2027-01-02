"""Step 18 answer key: every tagged HTML table, row by row, with each number's printed sign and place."""

import unittest

from evals.ingestion.html_tables import HtmlFact, find_tables


def _fact(value):
    return f'<ix:nonFraction name="us-gaap:A" contextRef="c1">{value}</ix:nonFraction>'


def _row(*cells):
    return "<tr>" + "".join(cell if cell.startswith("<td") else f"<td>{cell}</td>" for cell in cells) + "</tr>"


def _table(*rows):
    return "<table>" + "".join(rows) + "</table>"


class SignTests(unittest.TestCase):
    def _values(self, *cells):
        return [f.value for f in find_tables(_table(_row(*cells)))[0].facts]

    def test_parentheses_in_the_number_cell_print_a_negative(self):
        self.assertEqual(self._values("Purchases", f"({_fact('1,234')})"), [-1234.0])

    def test_parentheses_split_over_neighbour_cells_print_a_negative(self):
        self.assertEqual(self._values("Purchases", "$ (", _fact("1,234"), ")"), [-1234.0])

    def test_a_leading_minus_prints_a_negative(self):
        self.assertEqual(self._values("Other", f"−{_fact('5')}"), [-5.0])

    def test_an_unbracketed_number_is_positive_whatever_the_xbrl_sign(self):
        tagged = '<ix:nonFraction name="us-gaap:A" sign="-">1,234</ix:nonFraction>'

        self.assertEqual(self._values("Revenue", "$", tagged), [1234.0])


class PlaceTests(unittest.TestCase):
    def test_each_number_keeps_its_cell_and_column(self):
        table = _table(_row("Revenue", '<td colspan="2">$</td>', _fact("100"), "", _fact("90")))

        facts = find_tables(table)[0].facts

        self.assertEqual(facts, [HtmlFact(100.0, False, 2, 3), HtmlFact(90.0, False, 4, 5)])

    def test_a_number_inside_a_text_cell_is_a_caption_number(self):
        table = _table(_row(f"Common stock, ${_fact('0.00001')} par value", _fact("83,276")))

        captions = [f for f in find_tables(table)[0].facts if f.caption]

        self.assertEqual(captions, [HtmlFact(0.00001, True, None, None)])

    def test_dashes_rows_and_tables_without_tagged_numbers_are_left_out(self):
        html = _table(_row("Header", "2025")) + _table(_row("Title"), _row("Revenue", _fact("—")), _row("Cost", _fact("40")))

        tables = find_tables(html)

        self.assertEqual([t.position for t in tables], [1])
        self.assertEqual([row.cells for row in tables[0].rows], [("Cost", "40")])


class PeriodHeaderTests(unittest.TestCase):
    def _periods(self, *rows):
        return [f.period for f in find_tables(_table(*rows))[0].facts]

    def test_a_number_takes_the_period_header_cell_covering_its_column(self):
        header = _row("", '<td colspan="2">2025</td>', '<td colspan="2">2024</td>')

        periods = self._periods(header, _row("Revenue", "$", _fact("100"), "$", _fact("90")))

        self.assertEqual(periods, [("2025", 0), ("2024", 0)])

    def test_numbers_sharing_one_period_cell_keep_no_period(self):
        header = _row("", '<td colspan="3">2025</td>', '<td colspan="3">2024</td>')

        periods = self._periods(header, _row("Patents", _fact("50"), _fact("(20)"), _fact("30"), _fact("45"), _fact("(15)"),
                                             _fact("30")))

        self.assertEqual(periods, [None] * 6)

    def test_a_period_cell_over_two_number_columns_gives_no_period_even_on_a_row_with_one_number(self):
        header = _row("", '<td colspan="2">2025</td>')

        periods = self._periods(header, _row("Balance", _fact("957.6"), _fact("635")), _row("Repurchases", _fact("(18.1)"), ""))

        self.assertEqual(periods, [None, None, None])

    def test_a_dated_header_and_a_repeated_year_are_told_apart_by_position(self):
        header = _row("Dec. 31,", "2025", "2025")

        periods = self._periods(header, _row("Revenue", _fact("100"), _fact("90")))

        self.assertEqual(periods, [("2025", 0), ("2025", 1)])

    def test_a_row_of_other_text_is_no_period_header(self):
        periods = self._periods(_row("", "2025"), _row("Balance at 2024", "Note 1", "2023"), _row("Revenue", _fact("100")))

        self.assertEqual(periods, [("2025", 0)])

    def test_a_number_under_no_period_cell_has_none(self):
        self.assertEqual(self._periods(_row("", "2025"), _row("Revenue", "", _fact("100"))), [None])


if __name__ == "__main__":
    unittest.main()
