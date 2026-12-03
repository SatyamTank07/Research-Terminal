"""Grading one extracted value against the SEC answer key (evals/extraction/compare.py)."""

import unittest

from evals.extraction.compare import Band, grade


class PercentBandTests(unittest.TestCase):
    def test_bands_by_the_size_of_the_miss(self):
        cases = [
            (100.0, Band.PASS), (100.5, Band.PASS),      # 0.5% is still rounding
            (100.6, Band.MINOR), (102.0, Band.MINOR),
            (102.1, Band.MAJOR), (110.0, Band.MAJOR),
            (110.1, Band.CRITICAL), (150.0, Band.CRITICAL),
        ]
        for ours, band in cases:
            with self.subTest(ours=ours):
                self.assertEqual(grade(ours, 100.0).band, band)

    def test_a_low_value_is_graded_like_a_high_one(self):
        self.assertEqual(grade(99.5, 100.0).band, Band.PASS)
        self.assertEqual(grade(95.3, 100.0).band, Band.MAJOR)

    def test_the_difference_is_signed_against_the_sec_value(self):
        too_low = grade(65_648.0, 68_851.0)    # AMZN debt: a missed line
        too_high = grade(8_376.0, 8_153.0)     # TSLA debt: finance leases added

        self.assertAlmostEqual(too_low.diff_musd, -3_203.0)
        self.assertAlmostEqual(too_low.diff_pct, -4.652, places=3)
        self.assertEqual(too_low.band, Band.MAJOR)
        self.assertAlmostEqual(too_high.diff_pct, +2.735, places=3)
        self.assertEqual(too_high.band, Band.MAJOR)

    def test_a_negative_sec_value_keeps_the_sign_meaningful(self):
        result = grade(-110.0, -100.0)  # a loss 10% deeper than filed

        self.assertAlmostEqual(result.diff_pct, -10.0)
        self.assertEqual(result.band, Band.MAJOR)


class CriticalCheckTests(unittest.TestCase):
    def test_a_wrong_sign_is_critical_even_when_the_size_matches(self):
        result = grade(-4_500.0, 4_500.0)  # a tax benefit read as tax expense

        self.assertEqual((result.band, result.reason), (Band.CRITICAL, "wrong sign"))

    def test_a_x1000_scale_is_critical_both_ways(self):
        for ours in (94_827_000.0, 94.827):
            with self.subTest(ours=ours):
                result = grade(ours, 94_827.0)
                self.assertEqual((result.band, result.reason), (Band.CRITICAL, "x1,000 scale"))

    def test_our_value_missing_is_critical(self):
        result = grade(None, 94_827.0)

        self.assertEqual((result.band, result.reason), (Band.CRITICAL, "not extracted"))

    def test_our_zero_against_a_real_value_is_critical(self):
        self.assertEqual(grade(0.0, 455.0).band, Band.CRITICAL)


class AnswerKeyGapTests(unittest.TestCase):
    def test_no_sec_fact_is_no_key_whatever_we_extracted(self):
        for ours in (94_827.0, None):
            with self.subTest(ours=ours):
                result = grade(ours, None)
                self.assertEqual(result.band, Band.NO_KEY)
                self.assertIsNone(result.diff_pct)

    def test_zero_against_zero_passes(self):
        self.assertEqual(grade(0.0, 0.0).band, Band.PASS)

    def test_a_value_against_a_sec_zero_is_critical(self):
        result = grade(455.0, 0.0)

        self.assertEqual((result.band, result.reason), (Band.CRITICAL, "SEC value is 0"))
        self.assertEqual(result.diff_musd, 455.0)
