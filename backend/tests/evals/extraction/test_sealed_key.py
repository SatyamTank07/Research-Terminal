"""The sealed answer key of the holdout: merging the per-filing slices, reading a cell, and grading with it."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evals.extraction import filing_check, sealed_key
from evals.extraction.compare import Band
from evals.extraction.filing_check import GROUPS, IngestedFiling
from evals.extraction.key_slice import KeyCell
from evals.extraction.sealed_key import MERGED_KEY_NAME, cells_for, key_for_run, load_sealed_key, merge_slices, sealed_answer
from evals.ingest_eval_set import EVAL_SET, HOLDOUT

FIELDS = [field.name for fields in GROUPS.values() for field in fields]
FIRST, SECOND = list(HOLDOUT)[:2]


def _slice(ticker: str, fiscal_year: int = 2026, **overrides) -> dict:
    cells = [{"field": name, "value": 100.0, "status": "agreed"} for name in FIELDS]
    for name, cell in overrides.items():
        cells = [cell if c["field"] == name else c for c in cells]
    return {"ticker": ticker, "fiscal_year": fiscal_year, "period_end": f"{fiscal_year}-06-30", "built_on": "2026-12-20",
            "cells": cells}


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def _write(self, name: str, data: dict) -> None:
        (self.folder / name).write_text(json.dumps(data), encoding="utf-8")

    def _refused(self) -> str:
        with self.assertRaises(ValueError) as raised:
            merge_slices(self.folder)
        return str(raised.exception)

    def test_slices_merge_into_one_key_with_counts_by_status(self):
        self._write(f"{FIRST}.json", _slice(FIRST, revenue={"field": "revenue", "value": None, "status": "unclear"}))
        self._write(f"{SECOND}.json", _slice(SECOND))

        counts = merge_slices(self.folder)
        key = load_sealed_key(self.folder / MERGED_KEY_NAME)

        self.assertEqual(counts["filings"], 2)
        self.assertEqual(counts["unclear"], 1)
        self.assertEqual(counts["agreed"], 2 * len(FIELDS) - 1)
        self.assertEqual(set(key), {(FIRST, 2026), (SECOND, 2026)})
        self.assertEqual(key[(FIRST, 2026)]["revenue"], KeyCell("revenue", None, "unclear"))

    def test_merging_again_ignores_the_merged_key_itself(self):
        self._write(f"{FIRST}.json", _slice(FIRST))
        merge_slices(self.folder)

        self.assertEqual(merge_slices(self.folder)["filings"], 1)

    def test_a_slice_missing_a_field_is_refused(self):
        data = _slice(FIRST)
        data["cells"] = data["cells"][1:]
        self._write(f"{FIRST}.json", data)

        message = self._refused()

        self.assertIn(f"{FIRST}.json", message)
        self.assertIn(FIELDS[0], message)

    def test_an_unknown_field_or_status_is_refused(self):
        for cell in ({"field": "ebitda", "value": 1.0, "status": "agreed"}, {"field": FIELDS[0], "value": 1.0, "status": "guessed"}):
            with self.subTest(cell=cell):
                data = _slice(FIRST)
                data["cells"].append(cell) if cell["field"] == "ebitda" else data["cells"].__setitem__(0, cell)
                self._write(f"{FIRST}.json", data)
                self._refused()

    def test_an_agreed_or_decided_cell_without_a_value_is_refused_without_printing_any_value(self):
        for status in ("agreed", "decided"):
            with self.subTest(status=status):
                data = _slice(FIRST)
                data["cells"][0] = {"field": FIELDS[0], "value": None, "status": status}
                data["cells"][1] = {"field": FIELDS[1], "value": 4321.5, "status": "agreed"}
                self._write(f"{FIRST}.json", data)

                message = self._refused()

                self.assertIn(FIELDS[0], message)
                self.assertNotIn("4321", message)

    def test_a_company_outside_the_holdout_is_refused(self):
        outsider = next(iter(EVAL_SET))
        self._write(f"{outsider}.json", _slice(outsider))

        self.assertIn(f"{outsider}.json", self._refused())

    def test_a_misplaced_value_is_never_echoed_in_the_error(self):
        for cell in ({"field": "18342.5", "value": 1.0, "status": "agreed"}, {"field": FIELDS[0], "value": 1.0, "status": 18342.5}):
            with self.subTest(cell=cell):
                data = _slice(FIRST)
                data["cells"][0] = cell
                self._write(f"{FIRST}.json", data)

                message = self._refused()

                self.assertIn(f"{FIRST}.json", message)
                self.assertNotIn("18342", message)

    def test_a_slice_that_is_not_the_expected_json_is_refused_naming_the_file(self):
        for text in ("{not json", "[]", '{"ticker": "%s", "fiscal_year": 2026, "cells": "none"}' % FIRST,
                     '{"ticker": "%s", "fiscal_year": 2026, "cells": [7]}' % FIRST):
            with self.subTest(text=text):
                (self.folder / f"{FIRST}.json").write_text(text, encoding="utf-8")

                self.assertIn(f"{FIRST}.json", self._refused())

    def test_two_slices_for_the_same_filing_are_refused(self):
        self._write(f"{FIRST}.json", _slice(FIRST))
        self._write(f"{FIRST}-copy.json", _slice(FIRST))

        self._refused()


class ChosenFieldsTests(unittest.TestCase):
    """A sealed key built for a few chosen fields."""

    CHOSEN = ["interest_expense", "accounts_receivable"]

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def _merge(self, held, **kwargs):
        data = _slice(FIRST)
        data["cells"] = [c for c in data["cells"] if c["field"] in held]
        (self.folder / f"{FIRST}.json").write_text(json.dumps(data), encoding="utf-8")
        return merge_slices(self.folder, **kwargs)

    def test_the_merged_key_holds_the_chosen_fields_only(self):
        self.assertEqual(self._merge(self.CHOSEN, fields=self.CHOSEN)["agreed"], 2)

        self.assertEqual(set(load_sealed_key(self.folder / MERGED_KEY_NAME)[(FIRST, 2026)]), set(self.CHOSEN))

    def test_a_slice_with_another_field_or_without_a_chosen_one_is_refused(self):
        for held in (self.CHOSEN + ["revenue"], self.CHOSEN[:1]):
            with self.subTest(held=held), self.assertRaises(ValueError):
                self._merge(held, fields=self.CHOSEN)

    def test_without_a_choice_every_field_is_needed(self):
        with self.assertRaises(ValueError):
            self._merge(self.CHOSEN)

    def test_an_unknown_or_empty_choice_is_refused(self):
        for fields in (["ebitda"], []):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self._merge(self.CHOSEN, fields=fields)

    def test_a_merged_key_that_names_no_fields_grades_all_of_them(self):
        (self.folder / MERGED_KEY_NAME).write_text(json.dumps({"slices": [_slice(FIRST)]}), encoding="utf-8")

        self.assertEqual(set(load_sealed_key(self.folder / MERGED_KEY_NAME)[(FIRST, 2026)]), set(FIELDS))


class SealedAnswerTests(unittest.TestCase):
    def test_agreed_and_decided_cells_are_answers(self):
        for status in ("agreed", "decided"):
            answer, unclear = sealed_answer(KeyCell("revenue", 512.0, status))
            self.assertEqual((answer.value, answer.terms, answer.note, unclear), (512.0, (), "sealed key", False))

    def test_a_field_the_filing_does_not_report_has_no_answer(self):
        self.assertEqual(sealed_answer(KeyCell("noncontrolling_interests", None, "not_in_filing")), (None, False))

    def test_an_unclear_cell_is_flagged(self):
        self.assertEqual(sealed_answer(KeyCell("revenue", None, "unclear")), (None, True))


class KeyForRunTests(unittest.TestCase):
    def test_a_run_without_a_holdout_company_never_reads_the_key(self):
        with patch.object(sealed_key, "load_sealed_key") as load:
            self.assertIsNone(key_for_run({"AAPL", "GE"}, Path("/nowhere/key.json")))
        load.assert_not_called()

    def test_a_holdout_run_before_the_key_is_built_stops(self):
        with self.assertRaises(SystemExit) as stop:
            key_for_run({FIRST}, Path(tempfile.mkdtemp()) / MERGED_KEY_NAME)

        self.assertIn("holdout key not built yet", str(stop.exception))

    def test_a_holdout_filing_missing_from_the_key_stops_naming_only_its_ticker_and_year(self):
        with self.assertRaises(SystemExit) as stop:
            cells_for({(SECOND, 2026): {}}, FIRST, 2026)

        self.assertIn(f"{FIRST} 2026", str(stop.exception))


class GradingTests(unittest.TestCase):
    def test_a_holdout_filing_is_graded_against_its_sealed_cells(self):
        sealed = {name: KeyCell(name, 100.0, "agreed") for name in FIELDS}
        unclear, not_reported, passed = FIELDS[0], FIELDS[1], "revenue"
        sealed[unclear] = KeyCell(unclear, None, "unclear")
        sealed[not_reported] = KeyCell(not_reported, None, "not_in_filing")
        ours = {name: 100.0 for name in FIELDS}
        extraction = type("Extraction", (), {"annual": {2026: ours}, "balance": {2026: {}}})()
        filing = IngestedFiling(FIRST, 2026, "2026-06-30", ())

        with patch.object(filing_check, "our_extraction", return_value=extraction), \
                patch.object(filing_check, "diagnose", return_value=()):
            checked = filing_check.check_filing(filing, sealed, "sealed key")

        bands = {c.field.name: c.result.band for c in checked}
        self.assertEqual(bands[unclear], Band.UNCLEAR)
        self.assertEqual(bands[not_reported], Band.NO_KEY)
        self.assertEqual(bands[passed], Band.PASS)

    def test_a_field_the_key_does_not_grade_is_not_scored(self):
        extraction = type("Extraction", (), {"annual": {2026: {name: 100.0 for name in FIELDS}}, "balance": {2026: {}}})()

        with patch.object(filing_check, "our_extraction", return_value=extraction):
            checked = filing_check.check_filing(IngestedFiling(FIRST, 2026, "2026-06-30", ()),
                                                {"revenue": KeyCell("revenue", 100.0, "agreed")}, "sealed key")

        self.assertEqual([c.field.name for c in checked], ["revenue"])


class RunGuardTests(unittest.TestCase):
    def test_run_refuses_a_holdout_company_without_the_show_flag(self):
        from evals.extraction import run

        with patch.object(sys, "argv", ["run", "--ticker", FIRST, "--fiscal-year", "2026"]), \
                patch.object(run, "load_filing") as load, \
                patch("sys.stderr", io.StringIO()), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                run.main()
        load.assert_not_called()


class HiddenScoresTests(unittest.TestCase):
    def test_a_hidden_run_prints_no_score_per_company(self):
        from evals.extraction import scorecard

        cells = [(IngestedFiling(FIRST, 2026, "2026-06-30", ()), type("C", (), {"group": "free_cash_flow", "field": type("F", (), {"name": "revenue"})(), "ours": 1.0, "result": type("R", (), {"band": Band.PASS})()})())]
        for hidden, shown in ((True, False), (False, True)):
            with self.subTest(hidden=hidden):
                out = io.StringIO()
                with redirect_stdout(out):
                    scorecard.print_scores(cells, hidden)
                self.assertIn("Layer 1 extraction score", out.getvalue())
                self.assertEqual("revenue: 1 / 0 / 0" in out.getvalue(), hidden)
                self.assertIn("By field group:", out.getvalue())
                self.assertEqual("By company:" in out.getvalue(), shown)
                self.assertEqual(f"{FIRST}:" in out.getvalue(), shown)


if __name__ == "__main__":
    unittest.main()
