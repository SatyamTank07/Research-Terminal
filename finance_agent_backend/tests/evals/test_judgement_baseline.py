"""What a judgement baseline keeps, and what a later run is told against it."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.judgement_baseline import Graded, Judged, by_name, compare, finish, key_version, read

FOUND, MISSED, OPEN = Graded("found", True), Graded("missed", False), Graded("debatable", None)


def gap(points):
    return Graded(f"{points:+.1f} points", points == 0, abs(points))


def run(key="k1", model="m1", blocked=None, scores=None, **graded):
    return Judged(model, key, scores or {}, {"ACME": graded}, blocked or {})


class TestCompare(unittest.TestCase):
    def test_one_found_and_one_lost_is_a_change_though_the_totals_are_equal(self):
        before = run(scores={"found": (1, 2)}, a=FOUND, b=MISSED)
        self.assertEqual(compare(run(scores={"found": (1, 2)}, a=MISSED, b=FOUND), before),
                         ["WORSE ACME, a: found -> missed", "BETTER ACME, b: missed -> found"])

    def test_things_that_come_and_go(self):
        for now, before, told in (
                ({"a": MISSED}, {}, "WORSE ACME, a: not there -> missed"), ({"a": FOUND}, {}, "BETTER ACME, a: not there -> found"),
                ({}, {"a": MISSED}, "BETTER ACME, a: missed -> not there"), ({}, {"a": FOUND}, "WORSE ACME, a: found -> not there"),
                ({"a": OPEN}, {}, "CHANGED ACME, a: not there -> debatable"),
                ({"a": OPEN}, {"a": FOUND}, "CHANGED ACME, a: found -> debatable")):
            self.assertEqual(compare(run(**now), run(**before)), [told])

    def test_a_measured_gap_is_better_when_it_is_smaller_in_either_direction(self):
        for now, before, direction in ((0.2, -2.3, "BETTER"), (-2.4, 2.3, "WORSE"), (1.0, -1.0, "CHANGED")):
            self.assertTrue(compare(run(margin=gap(now)), run(margin=gap(before)))[0].startswith(direction))

    def test_another_key_or_model_is_told_even_when_nothing_else_changed(self):
        told = compare(run(key="k2", model="m2", a=FOUND), run(a=FOUND))
        self.assertIn("THE ANSWER KEY CHANGED", told[0])
        self.assertEqual(told[1:], ["another model: m1 -> m2", "no change"])

    def test_a_blocked_filing_is_not_compared_and_neither_are_totals_that_may_hold_it(self):
        now = Judged("m1", "k1", {"found": (9, 9)}, {"ACME": {"a": FOUND}}, {"OTHER": "out of date"})
        before = Judged("m1", "k1", {"found": (1, 1)}, {"ACME": {"a": FOUND}})
        self.assertEqual(compare(now, before), ["OTHER: not compared, out of date", "no change"])

    def test_no_change_is_never_said_when_nothing_was_compared(self):
        blocked = Judged("m1", "k1", blocked={"ACME": "out of date"})
        self.assertEqual(compare(blocked, run(a=FOUND)), ["ACME: not compared, out of date"])


class TestKeep(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "kept.json"

    def _finish(self, judged, save=True):
        with patch("builtins.print") as shown:
            code = finish(judged, self.path, save)
        return code, "\n".join(str(call.args[0]) for call in shown.call_args_list)

    def test_what_is_saved_reads_back_the_same(self):
        judged = run(scores={"found": (1, 2)}, a=FOUND, b=OPEN, margin=gap(-2.3))
        self.assertEqual(self._finish(judged)[0], 0)
        self.assertEqual(read(self.path), judged)
        self.assertEqual(self._finish(judged, save=False), (0, "\nAgainst the baseline\n  no change"))

    def test_an_unfinished_run_leaves_the_kept_baseline_alone(self):
        self._finish(run(a=FOUND))
        kept = self.path.read_text()
        doubtful = run(a=MISSED)
        doubtful.doubts.append("a label is open")
        for judged, why in ((run(a=MISSED, blocked={"OTHER": "out of date"}), "OTHER: out of date"), (doubtful, "a label is open"),
                            (Judged("m1", "k1"), "nothing was scored")):
            code, told = self._finish(judged)
            self.assertEqual((code, self.path.read_text()), (1, kept))
            self.assertIn(why, told.split("NOT saved")[1])

    def test_only_what_a_score_reads_makes_another_key(self):
        label = {"name": "gain", "verdict": "one-off", "reason": "r", "user_checked": False, "quotes": [{"chunk_id": "c1"}]}
        def version(**change):
            self.path.write_text(json.dumps([{"ticker": "ACME", "one_offs": [{**label, **change}]}]))
            return key_version(self.path)
        same = version()
        self.assertEqual(version(reason="another", user_checked=True, quotes=[]), same)
        self.assertNotEqual(version(verdict="normal cost"), same)

    def test_a_name_that_comes_back_is_kept(self):
        self.assertEqual(list(by_name([("a", FOUND), ("a", MISSED), ("a", OPEN)])), ["a", "a (2)", "a (3)"])


if __name__ == "__main__":
    unittest.main()
