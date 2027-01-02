"""The scorecard's --layers: refused without the tagged extractor, and the review tallies read from provenance."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evals.extraction import scorecard
from evals.extraction.compare import Band, Comparison


def cell(name, band):
    return SimpleNamespace(field=SimpleNamespace(name=name, our_keys=None), result=Comparison(band, None, None))


def entry(decision=None, ran=True):
    return {"status": "picked", "confidence": 0.5, "flag": None, "decision": decision, "confidence_ran": ran}


class LayersTests(unittest.TestCase):
    def test_layers_six_is_refused_without_the_tagged_extractor(self):
        with patch.object(sys, "argv", ["scorecard", "--layers", "6"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                scorecard.main()

    def test_tallies_count_flags_decisions_and_switches_against_the_key(self):
        filing = SimpleNamespace(ticker="EXCO", fiscal_year=2031)
        provenance = {
            "FY2031.revenue": entry("switched"), "FY2031.inventories": entry("switched"),
            "FY2031.net_income": entry("kept"), "FY2031.total_assets": entry("gap"),
            "FY2031.capital_expenditures": entry(), "FY2031.interest_expense": entry(ran=False),
        }
        checked = [cell("revenue", Band.PASS), cell("inventories", Band.MAJOR), cell("net_income", Band.PASS),
                   cell("total_assets", Band.PASS), cell("capital_expenditures", Band.PASS),
                   cell("interest_expense", Band.PASS), cell("goodwill", Band.NO_KEY)]
        with patch.object(scorecard, "our_extraction", return_value=SimpleNamespace(field_provenance=provenance)):
            tallies = scorecard.review_tallies([(filing, checked)], 6)
        self.assertEqual(tallies["flagged"], 4)
        self.assertEqual(tallies["decision switched"], 2)
        self.assertEqual(tallies["switch right"], 1)
        self.assertEqual(tallies["switch wrong"], 1)
        self.assertEqual(tallies["decision kept"], 1)
        self.assertEqual(tallies["decision gap"], 1)
        self.assertEqual(tallies["confidence not run"], 1)


if __name__ == "__main__":
    unittest.main()
