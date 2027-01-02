"""The saved extraction baseline and the diff against it (evals/extraction/baseline.py)."""

import json
import tempfile
import unittest
from pathlib import Path

from evals.extraction.baseline import BASELINE_PATH, Baseline, Case, diff, from_json, load, path_for, save, to_json
from evals.extraction.compare import Band


def case(ticker, field, band, ours=100.0, sec=100.0, fiscal_year=2024, diff_pct=0.0):
    return Case(ticker, fiscal_year, "valuation_bridge", field, ours, sec, band, diff_pct)


def baseline(*cases):
    return Baseline("2026-12-03", tuple(cases))


class FileTests(unittest.TestCase):
    def test_a_saved_baseline_loads_back_unchanged(self):
        saved = baseline(
            case("AMZN", "total_debt", Band.MAJOR, ours=65_648.0, sec=68_851.0, diff_pct=-4.652),
            case("AMZN", "noncontrolling_interests", Band.NO_KEY, ours=0.0, sec=None, diff_pct=None),
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baselines" / "extraction.json"
            save(saved, path)

            self.assertEqual(load(path), saved)

    def test_no_file_is_no_baseline(self):
        self.assertIsNone(load(Path(tempfile.gettempdir()) / "no-such-baseline.json"))

    def test_the_file_holds_the_score_and_one_case_per_line(self):
        text = to_json(baseline(case("AMZN", "total_debt", Band.PASS), case("AMZN", "cash_and_equivalents", Band.MAJOR)))

        self.assertEqual(json.loads(text)["score"], {"pct": 50.0, "passed": 1, "graded": 2, "wrong": 1, "gap": 0,
                                                     "no_key": 0, "unclear": 0})
        self.assertEqual(sum('"field": ' in line for line in text.splitlines()), 2)
        self.assertEqual(len([line for line in text.splitlines() if '"field": "total_debt"' in line]), 1)

    def test_a_case_without_our_value_counts_as_a_gap(self):
        text = to_json(baseline(case("AMZN", "total_debt", Band.CRITICAL, ours=None, diff_pct=None)))

        self.assertEqual((json.loads(text)["score"]["gap"], json.loads(text)["score"]["wrong"]), (1, 0))

    def test_each_extractor_keeps_its_own_baseline_file(self):
        self.assertEqual(path_for("names"), BASELINE_PATH)
        self.assertEqual(path_for("tagged").name, "extraction_tagged.json")
        self.assertEqual(path_for("tagged").parent, BASELINE_PATH.parent)

    def test_the_tagged_extractor_keeps_a_baseline_per_layers(self):
        self.assertEqual(path_for("tagged", 4).name, "extraction_tagged.json")
        self.assertEqual(path_for("tagged", 6).name, "extraction_tagged_l6.json")
        self.assertEqual(path_for("names", 6), BASELINE_PATH)

    def test_float_noise_is_rounded_away(self):
        text = to_json(baseline(case("AMZN", "total_debt", Band.PASS, ours=0.1 + 0.2, sec=0.3, diff_pct=1e-14)))

        row = from_json(text).cases[0]
        self.assertEqual((row.ours, row.diff_pct), (0.3, 0.0))


class DiffTests(unittest.TestCase):
    def test_a_fail_that_now_passes_is_fixed_and_a_pass_that_now_fails_is_regressed(self):
        saved = baseline(case("AMZN", "total_debt", Band.MAJOR), case("AMZN", "cash_and_equivalents", Band.PASS))
        current = [case("AMZN", "total_debt", Band.PASS), case("AMZN", "cash_and_equivalents", Band.CRITICAL)]

        changes = diff(saved, current)

        self.assertEqual([c.after.field for c in changes.fixed], ["total_debt"])
        self.assertEqual([c.after.field for c in changes.regressed], ["cash_and_equivalents"])
        self.assertEqual((changes.before.pct, changes.after.pct), (50.0, 50.0))  # same score, two real changes

    def test_a_fail_whose_band_moves_is_worse_or_better(self):
        saved = baseline(case("AMZN", "total_debt", Band.MINOR), case("AMZN", "cash_and_equivalents", Band.CRITICAL))
        current = [case("AMZN", "total_debt", Band.MAJOR), case("AMZN", "cash_and_equivalents", Band.MINOR)]

        changes = diff(saved, current)

        self.assertEqual([c.after.field for c in changes.worse], ["total_debt"])
        self.assertEqual([c.after.field for c in changes.better], ["cash_and_equivalents"])
        self.assertEqual((changes.fixed, changes.regressed), ((), ()))

    def test_moving_to_or_from_no_key_or_unclear_is_a_key_change_not_a_fix(self):
        saved = baseline(case("AMZN", "total_debt", Band.NO_KEY), case("AMZN", "cash_and_equivalents", Band.PASS),
                         case("AMZN", "interest_expense", Band.UNCLEAR))
        current = [case("AMZN", "total_debt", Band.PASS), case("AMZN", "cash_and_equivalents", Band.NO_KEY),
                   case("AMZN", "interest_expense", Band.PASS)]

        changes = diff(saved, current)

        self.assertEqual(len(changes.key_changed), 3)
        self.assertEqual((changes.fixed, changes.regressed), ((), ()))

    def test_a_band_that_moves_because_the_key_value_was_edited_is_a_key_change(self):
        saved = baseline(case("WMT", "revenue", Band.MINOR, ours=648_125.0, sec=642_637.0))
        current = [case("WMT", "revenue", Band.PASS, ours=648_125.0, sec=648_125.0)]

        changes = diff(saved, current)

        self.assertEqual([c.after.field for c in changes.key_changed], ["revenue"])
        self.assertEqual(changes.fixed, ())

    def test_a_key_value_equal_after_the_saved_rounding_is_not_an_edit(self):
        saved = from_json(to_json(baseline(case("AMZN", "total_debt", Band.MAJOR, sec=0.1 + 0.2))))
        current = [case("AMZN", "total_debt", Band.PASS, sec=0.1 + 0.2)]

        self.assertEqual([c.after.field for c in diff(saved, current).fixed], ["total_debt"])

    def test_an_unchanged_band_is_not_reported(self):
        changes = diff(baseline(case("AMZN", "total_debt", Band.MAJOR, ours=1.0)), [case("AMZN", "total_debt", Band.MAJOR, ours=2.0)])

        self.assertEqual(changes.fixed + changes.regressed + changes.worse + changes.better + changes.key_changed, ())

    def test_cases_only_one_run_has_are_added_or_removed(self):
        saved = baseline(case("AMZN", "total_debt", Band.PASS), case("AMZN", "cash_and_equivalents", Band.PASS))
        current = [case("AMZN", "total_debt", Band.PASS), case("AMZN", "interest_expense", Band.PASS)]

        changes = diff(saved, current)

        self.assertEqual([c.field for c in changes.added], ["interest_expense"])
        self.assertEqual([c.field for c in changes.removed], ["cash_and_equivalents"])

    def test_a_one_company_run_compares_that_company_only(self):
        saved = baseline(case("AMZN", "total_debt", Band.PASS), case("TSLA", "total_debt", Band.MAJOR))
        current = [case("AMZN", "total_debt", Band.PASS)]

        changes = diff(saved, current)

        self.assertEqual(changes.removed, ())  # TSLA was not run, not lost
        self.assertEqual((changes.before.graded, changes.before.pct), (1, 100.0))


if __name__ == "__main__":
    unittest.main()
