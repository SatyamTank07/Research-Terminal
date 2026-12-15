"""The key reviewer's input for one filing (evals/extraction/key_inputs.py): tables with tags stripped, recipes apart."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from evals.extraction import key_inputs
from evals.extraction.key_inputs import input_markdown, printed_tables, recipe_values, wanted_tags
from evals.ingest_eval_set import HOLDOUT

HTML = """<html><body><ix:header><ix:hidden>dei:EntityCentralIndexKey 0000320193</ix:hidden></ix:header>
<p>Consolidated Statements of Operations</p>
<table><tr><td>Total net sales</td><td>$</td><td><ix:nonFraction name="us-gaap:Revenues" contextRef="c1" scale="6">391,035</ix:nonFraction></td></tr>
<tr><td>Provision for income taxes</td><td><ix:nonFraction name="us-gaap:IncomeTaxExpenseBenefit" contextRef="c1" scale="6">29,749</ix:nonFraction></td></tr></table>
<p>Unrelated note</p>
<table><tr><td>Number of stores</td><td><ix:nonFraction name="aapl:NumberOfStores" contextRef="c1">535</ix:nonFraction></td></tr></table>
<table><tr><td>Plain text table</td><td>12</td></tr></table>
</body></html>"""


class PrintedTablesTests(unittest.TestCase):
    def test_only_tables_with_a_wanted_tag_are_kept_and_no_tag_is_shown(self):
        blocks = printed_tables(HTML, wanted_tags())

        self.assertEqual(len(blocks), 1)
        self.assertIn("Total net sales | 391,035", blocks[0])
        self.assertIn("Consolidated Statements of Operations", blocks[0])
        for hidden in ("us-gaap", "Revenues", "contextRef", "EntityCentralIndexKey", "$"):
            self.assertNotIn(hidden, blocks[0])

    def test_the_markdown_lists_every_field_and_points_at_the_rules(self):
        text = input_markdown("AAPL", 2024, "2024-09-28", ["### Table 1\n\nx | 1"])

        self.assertIn("2024-09-28", text)
        self.assertIn("answer_key/README.md", text)
        self.assertIn("**total_debt**", text)
        self.assertIn("**revenue**", text)


class RecipeValuesTests(unittest.TestCase):
    def test_each_field_gets_its_recipe_value_and_basis_or_none(self):
        fact = {"start": "2023-10-01", "end": "2024-09-28", "val": 391_035_000_000, "form": "10-K", "accn": "A1",
                "filed": "2024-11-01"}
        values = recipe_values({"Revenues": {"units": {"USD": [fact]}}}, "2024-09-28")

        self.assertEqual(values["revenue"], {"value": 391_035.0, "basis": "Revenues 391035"})
        self.assertIsNone(values["total_assets"])


class WriteInputsTests(unittest.TestCase):
    def test_without_a_cached_sec_file_or_user_agent_the_tables_are_written_and_the_recipes_are_left_out(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            filing = Path(tmp) / "x.htm"
            filing.write_text(HTML, encoding="utf-8")
            out = Path(tmp) / "out"
            with patch.object(key_inputs, "_stored_filing", return_value=(filing, "2024-09-28")), \
                    patch("evals.filing_cik.company_cik", return_value=320193), \
                    patch.object(key_inputs, "CACHE_DIR", Path(tmp) / "cache"), \
                    patch.object(key_inputs, "us_gaap_facts") as download:
                count = key_inputs.write_inputs("AAPL", 2024, out, None)

            download.assert_not_called()
            self.assertEqual(count, 1)
            self.assertIn("Total net sales", (out / "AAPL_2024.md").read_text(encoding="utf-8"))
            recipes = json.loads((out / "AAPL_2024_recipes.json").read_text(encoding="utf-8"))
            self.assertIsNone(recipes["recipes"])
            self.assertIn("no recipe values", recipes["note"])


class GuardTests(unittest.TestCase):
    def test_a_holdout_ticker_is_refused_outside_the_sealed_folder(self):
        argv = ["key_inputs", "--ticker", next(iter(HOLDOUT)), "--fiscal-year", "2026", "--out", "/tmp/x"]
        with patch.object(sys, "argv", argv), patch.object(key_inputs, "write_inputs") as write, \
                patch("sys.stderr", io.StringIO()), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                key_inputs.main()
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
