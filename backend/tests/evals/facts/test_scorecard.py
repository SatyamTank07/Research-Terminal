"""The fact-store scorecard (evals/facts/scorecard.py): stored facts keyed like the reader's, and totals."""

import unittest
from types import SimpleNamespace

from evals.facts.scorecard import FactStoreCard, stored_keys, total


def row(concept, start, end, value, unit="iso4217:USD", dimensions=None, decimals=-6):
    return SimpleNamespace(concept=concept, period_start=start, period_end=end, value=value, unit=unit,
                           dimensions=dimensions or {}, decimals=decimals)


class StoredKeysTests(unittest.TestCase):
    def test_only_valued_non_dimensional_us_gaap_facts_are_keyed(self):
        keys = stored_keys([
            row("us-gaap:Revenues", "2025-01-01", "2025-12-31", 100.0),
            row("us-gaap:Revenues", "2025-01-01", "2025-12-31", 60.0, dimensions={"a": "b"}),
            row("aapl:Custom", "2025-01-01", "2025-12-31", 1.0),
            row("us-gaap:Bar", None, "2025-12-31", None),
            row("us-gaap:GoodwillImpairmentLoss", "2025-05-01", "2025-05-01", 0.0),
            row("us-gaap:EarningsPerShareDiluted", "2025-01-01", "2025-12-31", 6.1, unit="iso4217:USD/xbrli:shares",
                decimals=2),
        ])
        self.assertEqual(set(keys), {("Revenues", "2025-01-01", "2025-12-31", "USD"),
                                     ("GoodwillImpairmentLoss", None, "2025-05-01", "USD"),
                                     ("EarningsPerShareDiluted", "2025-01-01", "2025-12-31", "USD/shares")})


class TotalTests(unittest.TestCase):
    def test_totals_add_counts_and_sec_checks_only_over_checked_filings(self):
        a = FactStoreCard("A", 2025, facts=10, in_tables=8, linked=8, statement_chunks=3, statement_chunks_with_facts=3,
                          calculation_arcs=5, presentation_arcs=9, sec_facts=4, sec_found=4, ours=4, ours_listed=4)
        b = FactStoreCard("B", 2025, facts=5, in_tables=5, linked=4, statement_chunks=3, statement_chunks_with_facts=2)
        out = total([a, b])
        self.assertEqual((out.facts, out.linked, out.in_tables, out.statement_chunks_with_facts), (15, 12, 13, 5))
        self.assertEqual((out.sec_found, out.sec_facts), (4, 4))
        self.assertIn("SEC found 4/4", out.line())
        self.assertIn("SEC not checked", b.line())


if __name__ == "__main__":
    unittest.main()
