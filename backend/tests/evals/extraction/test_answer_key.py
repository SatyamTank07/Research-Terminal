"""The reviewed eval and dev answer key: one slice per filing, checked on load (evals/extraction/answer_key.py)."""

import json
import tempfile
import unittest
from pathlib import Path

from evals.extraction.answer_key import KEY_DIR, load_answer_key, slice_name
from evals.extraction.filing_check import GROUPS
from evals.extraction.key_slice import KeyCell
from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT

FIELDS = [field.name for fields in GROUPS.values() for field in fields]
EVAL_TICKER = next(iter(EVAL_SET))
DEV_TICKER = next(iter(DEV_SET))


def _slice(ticker: str, fiscal_year: int = 2025, **overrides) -> dict:
    cells = [{"field": name, "value": 100.0, "status": "agreed", "source": "tag", "basis": "Tag"} for name in FIELDS]
    for name, cell in overrides.items():
        cells = [dict(cell, field=name) if c["field"] == name else c for c in cells]
    return {"ticker": ticker, "fiscal_year": fiscal_year, "period_end": f"{fiscal_year}-12-31", "cells": cells}


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def _write(self, data: dict, name: str = "") -> None:
        name = name or slice_name(data["ticker"], data["fiscal_year"])
        (self.folder / name).write_text(json.dumps(data), encoding="utf-8")

    def _refused(self) -> str:
        with self.assertRaises(ValueError) as raised:
            load_answer_key(self.folder)
        return str(raised.exception)

    def test_eval_and_dev_slices_load_with_their_evidence(self):
        decided = {"value": 2259.0, "status": "decided", "source": "printed", "basis": "Interest: Debt 2,259",
                   "reason": "Finance-lease interest is left out."}
        self._write(_slice(EVAL_TICKER, interest_expense=decided))
        self._write(_slice(DEV_TICKER))

        key = load_answer_key(self.folder)

        self.assertEqual(set(key), {(EVAL_TICKER, 2025), (DEV_TICKER, 2025)})
        self.assertEqual(key[(EVAL_TICKER, 2025)]["interest_expense"],
                         KeyCell("interest_expense", 2259.0, "decided", "printed", "Interest: Debt 2,259",
                                 "Finance-lease interest is left out."))

    def test_a_decided_or_unclear_cell_without_a_reason_is_refused(self):
        for status, value in (("decided", 5.0), ("unclear", None)):
            with self.subTest(status=status):
                self._write(_slice(EVAL_TICKER, revenue={"value": value, "status": status, "source": "printed"}))

                message = self._refused()

                self.assertIn("revenue", message)
                self.assertIn("reason", message)

    def test_a_value_without_a_source_or_with_an_unknown_one_is_refused(self):
        for cell in ({"value": 5.0, "status": "agreed"}, {"value": 5.0, "status": "agreed", "source": "guess"}):
            with self.subTest(cell=cell):
                self._write(_slice(EVAL_TICKER, revenue=cell))

                self.assertIn("source", self._refused())

    def test_a_holdout_company_is_refused(self):
        self._write(_slice(next(iter(HOLDOUT))))

        self.assertIn("eval or dev", self._refused())

    def test_a_file_named_for_another_filing_is_refused(self):
        self._write(_slice(EVAL_TICKER, 2024), name=slice_name(EVAL_TICKER, 2025))

        self.assertIn("another filing", self._refused())

    def test_a_slice_missing_a_field_is_refused(self):
        data = _slice(EVAL_TICKER)
        data["cells"] = data["cells"][1:]
        self._write(data)

        self.assertIn(FIELDS[0], self._refused())

    def test_the_committed_key_loads(self):
        key = load_answer_key(KEY_DIR)

        for ticker, _ in key:
            self.assertIn(ticker, {*EVAL_SET, *DEV_SET})


if __name__ == "__main__":
    unittest.main()
