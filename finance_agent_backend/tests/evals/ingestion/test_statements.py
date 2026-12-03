"""Step 17: each primary statement is stored as a table and the Auditor's table search returns it."""

import unittest

from evals.ingestion.html_statements import HtmlStatement
from evals.ingestion.statements import check_statements
from evals.ingestion.stored import StoredTable

NUMBERS = tuple(str(n) for n in range(100, 120))  # 20 numbers
BALANCE = HtmlStatement("balance_sheet", 1, 1, NUMBERS)


def _chunk(chunk_id, numbers, item="Item 8"):
    return StoredTable(chunk_id, item, "| " + " | ".join(f"{int(n):,}" for n in numbers) + " |")


def _balance_checks(tables, picked):
    stored, findable = check_statements({"balance_sheet": BALANCE}, tables, {"balance_sheet": picked})[2:4]
    return stored, findable


def _status(result):
    return result.detail.split(":")[0]


class StoredTests(unittest.TestCase):
    def test_a_statement_in_one_chunk_is_stored_and_found(self):
        tables = [_chunk("note", ["5"]), _chunk("bs", NUMBERS)]

        stored, findable = _balance_checks(tables, "bs")

        self.assertEqual((stored.passed, stored.shown), (True, "100%"))
        self.assertEqual((findable.passed, findable.shown), (True, "FOUND"))

    def test_lost_numbers_below_95_percent_fail_and_never_read_as_95(self):
        tables = [_chunk("bs", NUMBERS[:18])]

        stored, findable = _balance_checks(tables, "bs")

        self.assertEqual((stored.passed, stored.shown), (False, "90% PART"))
        self.assertTrue(findable.passed, "the search returned the statement's only chunk; the loss is the stored FAIL")

    def test_a_value_printed_twice_must_be_stored_twice(self):
        twice = HtmlStatement("balance_sheet", 1, 1, NUMBERS + NUMBERS[:2])

        stored = check_statements({"balance_sheet": twice}, [_chunk("bs", NUMBERS)], {"balance_sheet": "bs"})[2]

        self.assertEqual(stored.shown, "90% PART")

    def test_a_statement_stored_over_neighbouring_chunks_is_split_and_one_piece_is_not_findable(self):
        tables = [_chunk("assets", NUMBERS[:12]), _chunk("liabilities", NUMBERS[12:]), _chunk("note", ["9"])]

        stored, findable = _balance_checks(tables, "assets")

        self.assertEqual((stored.passed, stored.shown), (True, "SPLIT 100%"))
        self.assertEqual((findable.passed, _status(findable), findable.shown), (False, "ONE PIECE", "1 PIECE 60%"))

    def test_a_page_footer_chunk_between_the_halves_does_not_break_the_split(self):
        tables = [_chunk("operating", NUMBERS[:14]), _chunk("footer", ["2025", "47"]), _chunk("financing", NUMBERS[14:])]

        stored, findable = _balance_checks(tables, "operating")

        self.assertEqual(stored.shown, "SPLIT 100%")
        self.assertIn("3 neighbouring chunks", stored.detail)
        self.assertEqual(findable.shown, "1 PIECE 70%")

    def test_the_same_numbers_far_away_do_not_complete_a_split(self):
        tables = [_chunk("assets", NUMBERS[:12]), _chunk("other", ["1"]), _chunk("x", ["2"]), _chunk("y", ["3"]),
                  _chunk("liabilities", NUMBERS[12:])]

        stored, _ = _balance_checks(tables, "assets")

        self.assertEqual((stored.passed, stored.shown), (False, "60% PART"))


class FindableTests(unittest.TestCase):
    def test_another_table_is_wrong(self):
        tables = [_chunk("note", NUMBERS[:2], "Item 14"), _chunk("bs", NUMBERS)]

        _, findable = _balance_checks(tables, "note")

        self.assertEqual((findable.passed, findable.shown), (False, "WRONG 10%"))
        self.assertIn("Item 14", findable.detail)

    def test_nothing_returned_fails(self):
        _, findable = _balance_checks([_chunk("bs", NUMBERS)], None)

        self.assertEqual((findable.passed, findable.shown), (False, "NONE"))

    def test_a_full_copy_of_the_statement_counts_as_found(self):
        tables = [_chunk("bs", NUMBERS), _chunk("copy", NUMBERS)]

        _, findable = _balance_checks(tables, "copy")

        self.assertTrue(findable.passed)


class CheckStatementsTests(unittest.TestCase):
    def test_two_checks_per_statement_in_order(self):
        names = [r.check for r in check_statements({}, [], {})]

        self.assertEqual(names, ["income_stored", "income_findable", "balance_stored", "balance_findable",
                                 "cash_flow_stored", "cash_flow_findable"])

    def test_a_statement_missing_from_the_html_is_unverified_neither_pass_nor_fail(self):
        results = check_statements({}, [_chunk("bs", NUMBERS)], {})

        self.assertTrue(all(r.passed is None and r.shown == "UNVERIFIED" for r in results))

    def test_no_stored_table_at_all_fails_stored(self):
        stored, findable = _balance_checks([], None)

        self.assertEqual((stored.passed, stored.shown, findable.shown), (False, "0% PART", "NONE"))


if __name__ == "__main__":
    unittest.main()
