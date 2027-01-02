"""How much a bridge-field error moves fair value per share (evals/extraction/valuation_bridge/per_share_impact.py)."""

import unittest

from evals.extraction.valuation_bridge.per_share_impact import per_share_impact, valuation_share_count

AMZN_SEC = {"weighted_diluted_shares": 10_827.0, "period_end_shares_outstanding": 10_731.0}
TSLA_SEC = {"weighted_diluted_shares": 3_528.0, "period_end_shares_outstanding": 3_751.0}
NVDA_SEC = {"weighted_diluted_shares": 24_514.0, "period_end_shares_outstanding": 24_304.0}


class DollarFieldImpactTests(unittest.TestCase):
    def test_debt_too_low_makes_fair_value_too_high(self):
        # AMZN FY2025: 3,203 of debt missed, spread over 10,827 shares.
        impact = per_share_impact("total_debt", 65_648.0, 68_851.0, AMZN_SEC, AMZN_SEC)

        self.assertAlmostEqual(impact.usd_per_share, 3_203.0 / 10_827.0)
        self.assertAlmostEqual(impact.usd_per_share, 0.2958, places=4)

    def test_debt_too_high_makes_fair_value_too_low_over_the_larger_share_count(self):
        # TSLA FY2025: 223 of finance leases added; the valuation divides by the period-end 3,751.
        impact = per_share_impact("total_debt", 8_376.0, 8_153.0, TSLA_SEC, TSLA_SEC)

        self.assertAlmostEqual(impact.usd_per_share, -223.0 / 3_751.0)

    def test_cash_and_securities_errors_move_fair_value_the_same_way(self):
        self.assertGreater(per_share_impact("cash_and_equivalents", 101.0, 100.0, AMZN_SEC, AMZN_SEC).usd_per_share, 0)
        self.assertGreater(per_share_impact("marketable_securities", 101.0, 100.0, AMZN_SEC, AMZN_SEC).usd_per_share, 0)

    def test_noncontrolling_interests_move_it_against_the_error(self):
        self.assertLess(per_share_impact("noncontrolling_interests", 800.0, 728.0, TSLA_SEC, TSLA_SEC).usd_per_share, 0)

    def test_a_match_has_zero_impact(self):
        self.assertEqual(per_share_impact("total_debt", 98_657.0, 98_657.0, AMZN_SEC, AMZN_SEC).usd_per_share, 0.0)

    def test_our_share_count_is_the_fallback_divisor(self):
        impact = per_share_impact("total_debt", 90.0, 100.0, {"weighted_diluted_shares": 10.0}, {})

        self.assertAlmostEqual(impact.usd_per_share, 1.0)


class ShareCountImpactTests(unittest.TestCase):
    def test_a_missing_count_that_the_valuation_does_not_use_costs_nothing(self):
        # NVDA FY2026: period-end not extracted; the valuation divides by the weighted 24,514 either way.
        ours = {"weighted_diluted_shares": 24_514.0, "period_end_shares_outstanding": None}

        impact = per_share_impact("period_end_shares_outstanding", None, 24_304.0, ours, NVDA_SEC)

        self.assertEqual(impact.pct_of_fair_value, 0.0)

    def test_a_count_too_high_lowers_fair_value_in_proportion(self):
        impact = per_share_impact("weighted_diluted_shares", 11_909.7, 10_827.0, AMZN_SEC, AMZN_SEC)

        self.assertAlmostEqual(impact.pct_of_fair_value, (10_827.0 / 11_909.7 - 1) * 100)
        self.assertLess(impact.pct_of_fair_value, 0)

    def test_a_count_below_the_other_one_costs_nothing(self):
        # TSLA's valuation uses the period-end 3,751; a wrong but smaller weighted count does not change it.
        self.assertEqual(per_share_impact("weighted_diluted_shares", 3_000.0, 3_528.0, TSLA_SEC, TSLA_SEC).pct_of_fair_value, 0.0)

    def test_the_valuation_divides_by_the_larger_count(self):
        self.assertEqual(valuation_share_count(TSLA_SEC), 3_751.0)
        self.assertEqual(valuation_share_count({"weighted_diluted_shares": 24_514.0}), 24_514.0)
        self.assertIsNone(valuation_share_count({}))


class NoImpactTests(unittest.TestCase):
    def test_no_sec_answer_or_a_field_outside_the_bridge_has_no_impact(self):
        self.assertIsNone(per_share_impact("marketable_securities", 51_951.0, None, NVDA_SEC, NVDA_SEC))
        self.assertIsNone(per_share_impact("revenue", 1.0, 2.0, NVDA_SEC, NVDA_SEC))

    def test_a_dollar_value_we_did_not_extract_has_no_impact_figure(self):
        self.assertIsNone(per_share_impact("total_debt", None, 8_468.0, NVDA_SEC, NVDA_SEC))
