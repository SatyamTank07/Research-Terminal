"""Step 17 answer key: the 3 primary statements found in the original HTML by their XBRL concepts."""

import unittest

from evals.ingestion.html_statements import Fact, find_statements, number_value, numbers_in, table_facts


def _fact(concept, value="1,000"):
    return f'<ix:nonFraction name="us-gaap:{concept}" contextRef="c1">{value}</ix:nonFraction>'


def _table(*cells):
    return "<table>" + "".join(f"<tr><td>{cell}</td></tr>" for cell in cells) + "</table>"


INCOME = _table(_fact("Revenues", "391,035"), _fact("IncomeTaxExpenseBenefit", "29,749"), _fact("NetIncomeLoss", "93,736"),
                _fact("EarningsPerShareDiluted", "6.08"))
EPS_NOTE = _table(_fact("NetIncomeLoss", "93,736"), _fact("EarningsPerShareDiluted", "6.08"))
BALANCE = _table(_fact("Assets", "364,980"), _fact("Liabilities", "308,030"),
                 _fact("LiabilitiesAndStockholdersEquity", "364,980"))
CASH_OPERATING_INVESTING = _table(_fact("NetCashProvidedByUsedInOperatingActivities", "118,254"),
                                  _fact("NetCashProvidedByUsedInInvestingActivities", "2,935"))
CASH_FINANCING = _table(_fact("NetCashProvidedByUsedInFinancingActivities", "(121,983)"))


class NumberValueTests(unittest.TestCase):
    def test_printed_formats_of_one_value_compare_equal(self):
        self.assertEqual(number_value("2,407.40"), number_value("2407.4"))
        self.assertEqual(number_value("100,000,000"), "100000000")
        self.assertEqual(number_value("0.00001"), "0.00001")

    def test_words_and_dashes_are_no_number(self):
        self.assertIsNone(number_value("no"))
        self.assertIsNone(number_value("â€”"))

    def test_stored_text_numbers_are_normalized_like_the_facts(self):
        self.assertEqual(numbers_in("| Basic | 2,407.40 | (470) | $0.83 |"), ["2407.4", "470", "0.83"])


class TableFactsTests(unittest.TestCase):
    def test_a_number_wrapped_in_two_nested_tags_counts_once(self):
        nested = '<table><tr><td><ix:nonFraction name="us-gaap:A"><ix:nonFraction name="us-gaap:B">50,400,000' \
                 "</ix:nonFraction></ix:nonFraction></td></tr></table>"

        self.assertEqual(table_facts(nested), [[Fact("B", "50400000")]])

    def test_a_dash_keeps_its_concept_but_is_no_number(self):
        self.assertEqual(table_facts(_table(_fact("Goodwill", "—"))), [[Fact("Goodwill", None)]])

    def test_a_table_without_tagged_numbers_is_kept_empty_so_positions_hold(self):
        self.assertEqual(len(table_facts(_table("Index to statements") + INCOME)), 2)


class FindStatementsTests(unittest.TestCase):
    def test_each_statement_is_found_by_its_concepts(self):
        found = find_statements(table_facts(INCOME + BALANCE + CASH_OPERATING_INVESTING + CASH_FINANCING))

        self.assertEqual((found["income_statement"].first_table, found["balance_sheet"].first_table), (0, 1))
        self.assertEqual(found["balance_sheet"].numbers, ("364980", "308030", "364980"))

    def test_a_statement_printed_over_two_tables_is_found_as_one(self):
        cash = find_statements(table_facts(CASH_OPERATING_INVESTING + CASH_FINANCING))["cash_flow"]

        self.assertEqual((cash.first_table, cash.tables), (0, 2))
        self.assertEqual(cash.numbers, ("118254", "2935", "121983"))

    def test_the_smallest_run_wins_over_one_that_takes_in_a_neighbour(self):
        balance = find_statements(table_facts(INCOME + BALANCE))["balance_sheet"]

        self.assertEqual((balance.first_table, balance.tables), (1, 1))

    def test_an_eps_note_without_the_tax_line_is_not_the_income_statement(self):
        self.assertNotIn("income_statement", find_statements(table_facts(EPS_NOTE)))

    def test_among_same_size_runs_the_fuller_table_wins(self):
        summary = _table(_fact("IncomeTaxExpenseBenefit", "29,749"), _fact("EarningsPerShareDiluted", "6.08"))

        found = find_statements(table_facts(summary + INCOME))

        self.assertEqual(found["income_statement"].first_table, 1)

    def test_a_filing_without_the_concepts_has_no_statement(self):
        self.assertEqual(find_statements(table_facts(EPS_NOTE)), {})


if __name__ == "__main__":
    unittest.main()
