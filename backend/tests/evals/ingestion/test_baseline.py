"""The saved ingestion baseline and the diff against it (evals/ingestion/baseline.py)."""

import json
import tempfile
import unittest
from pathlib import Path

from evals.ingestion.baseline import Baseline, Case, Wrong, diff, from_json, load, save, to_json
from evals.ingestion.check import CheckResult


def case(check, state="PASS", shown=None, ticker="CVX", fiscal_year=2025):
    return Case(ticker, fiscal_year, check, state, shown or state)


def wrong(row, reason="ROW LOST", stored_in="Item 14 'Year ended December 31'", ticker="CVX", values=(184432.0,)):
    return Wrong(ticker, 2025, 7, row, reason, stored_in, values)


def baseline(cases, rows=()):
    filings = {"CVX 2025": {"accession": "0000093410-26-000012", "html": "cvx-20251231.htm"}}
    return Baseline("2026-12-03", {"CVX": "2026-12-03"}, filings, tuple(cases), tuple(rows))


class FileTests(unittest.TestCase):
    def test_a_saved_baseline_loads_back_unchanged(self):
        saved = baseline([case("table_cells", "FAIL", "88.2%"), case("item_1", "UNVERIFIED")],
                         [wrong("Sales and other operating revenues", values=(184432.0, -1095.0))])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baselines" / "ingestion.json"
            save(saved, path)

            self.assertEqual(load(path), saved)

    def test_no_file_is_no_baseline(self):
        self.assertIsNone(load(Path(tempfile.gettempdir()) / "no-such-ingestion-baseline.json"))

    def test_the_file_holds_the_score_and_one_case_and_one_wrong_row_per_line(self):
        cases = [case("sec_10k"), case("table_cells", "FAIL", "88.2%"), case("sec_10k", ticker="PG"),
                 case("item_1", "UNVERIFIED", ticker="AAPL")]
        text = to_json(baseline(cases, [wrong("Revenue"), wrong("Cost")]))

        self.assertEqual(json.loads(text)["score"], {"pct": 50.0, "clean": 1, "filings": 2, "unverified": 1})
        self.assertEqual(sum('"check": ' in line for line in text.splitlines()), 4)
        self.assertEqual(sum('"reason": ' in line for line in text.splitlines()), 2)

    def test_a_case_is_built_from_a_check_result(self):
        self.assertEqual(Case.of("CVX", 2025, CheckResult("table_cells", False, "...", "88.2%")),
                         Case("CVX", 2025, "table_cells", "FAIL", "88.2%"))
        self.assertEqual(Case.of("CVX", 2025, CheckResult("item_1", None, "...")).state, "UNVERIFIED")


class DiffTests(unittest.TestCase):
    def test_fixed_and_regressed_show_even_when_the_score_stays_flat(self):
        saved = baseline([case("table_cells", "FAIL", "88.2%"), case("sec_10k", ticker="PG")])
        current = [case("table_cells", "PASS", "99.9%"), case("sec_10k", "FAIL", ticker="PG")]

        changes = diff(saved, current, [])

        self.assertEqual([c.after.check for c in changes.fixed], ["table_cells"])
        self.assertEqual([c.after.ticker for c in changes.regressed], ["PG"])
        self.assertEqual((str(changes.before), str(changes.after)), ("50.0% (1/2)", "50.0% (1/2)"))

    def test_a_fail_whose_percent_moves_is_better_or_worse_and_one_without_is_changed(self):
        saved = baseline([case("table_cells", "FAIL", "88.2%"), case("item_8", "FAIL", "64% PART"),
                          case("income_findable", "FAIL", "NONE")])
        current = [case("table_cells", "FAIL", "95.0%"), case("item_8", "FAIL", "60% PART"),
                   case("income_findable", "FAIL", "WRONG 2%")]

        changes = diff(saved, current, [])

        self.assertEqual([c.after.check for c in changes.better], ["table_cells"])
        self.assertEqual([c.after.check for c in changes.worse], ["item_8"])
        self.assertEqual([c.after.check for c in changes.changed], ["income_findable"])

    def test_to_or_from_unverified_or_no_html_is_an_answer_key_change(self):
        saved = baseline([case("item_1", "UNVERIFIED"), case("item_3", "FAIL", "NO HTML")])
        current = [case("item_1", "PASS", "99%"), case("item_3", "PASS", "100%")]

        changes = diff(saved, current, [])

        self.assertEqual([c.after.check for c in changes.key_changed], ["item_1", "item_3"])
        self.assertEqual(changes.fixed, ())

    def test_a_pass_that_stays_a_pass_is_no_change(self):
        changes = diff(baseline([case("table_values", "PASS", "99.6%")]), [case("table_values", "PASS", "99.4%")], [])

        self.assertEqual((changes.fixed, changes.regressed, changes.better, changes.worse, changes.changed), ((),) * 5)

    def test_wrong_rows_are_matched_by_html_table_row_and_reason_not_by_where_they_are_stored(self):
        saved = baseline([case("table_cells", "FAIL", "88.2%")],
                         [wrong("Sales and other operating revenues"), wrong("Operating expenses")])
        current = [wrong("Sales and other operating revenues", stored_in="Item 8 'Year ended December 31'"),
                   wrong("Notes due 2025", reason="WRONG CELL")]

        changes = diff(saved, [case("table_cells", "FAIL", "90.0%")], current)

        self.assertEqual([w.row for w in changes.new_wrong], ["Notes due 2025"])
        self.assertEqual([w.row for w in changes.gone_wrong], ["Operating expenses"])

    def test_a_ticker_run_compares_that_company_only(self):
        saved = baseline([case("sec_10k"), case("sec_10k", "FAIL", ticker="PG")], [wrong("Revenue", ticker="PG")])

        changes = diff(saved, [case("sec_10k")], [])

        self.assertEqual((changes.removed, changes.gone_wrong), ((), ()))
        self.assertEqual(str(changes.before), "100.0% (1/1)")


if __name__ == "__main__":
    unittest.main()
