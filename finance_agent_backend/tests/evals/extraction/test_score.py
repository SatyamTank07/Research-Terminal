"""The extraction layer score (evals/extraction/score.py): correct, wrong and gap."""

import unittest

from evals.extraction.compare import Band
from evals.extraction.score import score, scores_by

VALUE = 1.0  # any extracted value


def given(*bands):
    """Cells where the extractor gave a value."""
    return [(band, VALUE) for band in bands]


class ScoreTests(unittest.TestCase):
    def test_the_score_is_the_pass_share_of_graded_checks(self):
        result = score(given(Band.PASS, Band.PASS, Band.PASS, Band.MAJOR))

        self.assertEqual((result.passed, result.graded, result.pct), (3, 4, 75.0))

    def test_minor_major_and_critical_are_all_misses(self):
        self.assertEqual(score(given(Band.PASS, Band.MINOR, Band.MAJOR, Band.CRITICAL)).pct, 25.0)

    def test_a_miss_with_a_value_is_wrong_and_one_without_is_a_gap(self):
        result = score(given(Band.PASS, Band.MAJOR) + [(Band.CRITICAL, None), (Band.CRITICAL, None)])

        self.assertEqual((result.passed, result.wrong, result.gap), (1, 1, 2))
        self.assertEqual((result.wrong_pct, result.gap_pct), (25.0, 50.0))

    def test_no_key_is_left_out_of_the_score(self):
        result = score(given(Band.PASS) + [(Band.NO_KEY, None), (Band.NO_KEY, VALUE)])

        self.assertEqual((result.graded, result.no_key, result.pct, result.gap), (1, 2, 100.0, 0))
        self.assertEqual(str(result), "100.0% (1/1 PASS; wrong 0.0%, gap 0.0%; 2 NO KEY left out)")

    def test_unclear_cells_are_left_out_of_the_score(self):
        result = score(given(Band.PASS, Band.MAJOR, Band.UNCLEAR, Band.UNCLEAR))

        self.assertEqual((result.passed, result.graded, result.unclear, result.pct), (1, 2, 2, 50.0))
        self.assertEqual(str(result), "50.0% (1/2 PASS; wrong 50.0%, gap 0.0%; 0 NO KEY, 2 UNCLEAR left out)")

    def test_nothing_graded_has_no_score(self):
        self.assertIsNone(score([(Band.NO_KEY, None)]).pct)
        self.assertEqual(str(score([])), "- (0/0 PASS; wrong -, gap -; 0 NO KEY left out)")


class ScoresByTests(unittest.TestCase):
    def test_one_score_per_key_in_first_seen_order(self):
        cells = [("TSLA", Band.PASS, VALUE), ("AMZN", Band.MAJOR, None), ("TSLA", Band.NO_KEY, None),
                 ("AMZN", Band.PASS, VALUE)]

        scores = scores_by(cells)

        self.assertEqual(list(scores), ["TSLA", "AMZN"])
        self.assertEqual((scores["TSLA"].pct, scores["TSLA"].no_key), (100.0, 1))
        self.assertEqual((scores["AMZN"].pct, scores["AMZN"].gap), (50.0, 1))


if __name__ == "__main__":
    unittest.main()
