"""The extraction layer score (evals/extraction/score.py)."""

import unittest

from evals.extraction.compare import Band
from evals.extraction.score import score, scores_by


class ScoreTests(unittest.TestCase):
    def test_the_score_is_the_pass_share_of_graded_checks(self):
        result = score([Band.PASS, Band.PASS, Band.PASS, Band.MAJOR])

        self.assertEqual((result.passed, result.graded, result.pct), (3, 4, 75.0))

    def test_minor_major_and_critical_are_all_misses(self):
        self.assertEqual(score([Band.PASS, Band.MINOR, Band.MAJOR, Band.CRITICAL]).pct, 25.0)

    def test_no_key_is_left_out_of_the_score(self):
        result = score([Band.PASS, Band.NO_KEY, Band.NO_KEY])

        self.assertEqual((result.graded, result.no_key, result.pct), (1, 2, 100.0))
        self.assertEqual(str(result), "100.0% (1/1 PASS, 2 NO KEY left out)")

    def test_an_accepted_definition_difference_is_left_out_of_the_score(self):
        result = score([Band.PASS, Band.MAJOR, Band.ACCEPTED])

        self.assertEqual((result.graded, result.accepted, result.pct), (2, 1, 50.0))
        self.assertEqual(str(result), "50.0% (1/2 PASS, 0 NO KEY, 1 ACCEPTED left out)")

    def test_an_unclear_cell_of_the_sealed_key_is_left_out_of_the_score(self):
        result = score([Band.PASS, Band.MAJOR, Band.UNCLEAR, Band.UNCLEAR])

        self.assertEqual((result.passed, result.graded, result.unclear, result.pct), (1, 2, 2, 50.0))
        self.assertEqual(str(result), "50.0% (1/2 PASS, 0 NO KEY, 2 UNCLEAR left out)")

    def test_nothing_graded_has_no_score(self):
        self.assertIsNone(score([Band.NO_KEY]).pct)
        self.assertEqual(str(score([])), "- (0/0 PASS, 0 NO KEY left out)")


class ScoresByTests(unittest.TestCase):
    def test_one_score_per_key_in_first_seen_order(self):
        cells = [("TSLA", Band.PASS), ("AMZN", Band.MAJOR), ("TSLA", Band.NO_KEY), ("AMZN", Band.PASS)]

        scores = scores_by(cells)

        self.assertEqual(list(scores), ["TSLA", "AMZN"])
        self.assertEqual((scores["TSLA"].pct, scores["TSLA"].no_key), (100.0, 1))
        self.assertEqual(scores["AMZN"].pct, 50.0)


if __name__ == "__main__":
    unittest.main()
