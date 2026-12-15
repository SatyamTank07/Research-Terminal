"""The adapter: resolved fields fill the same ExtractionResult the Auditor reads from the names extractor."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.agents.specialized.financial_auditor.context import tagged
from app.agents.specialized.financial_auditor.context.tagged.adapter import to_extraction_result, year_of_period
from app.agents.specialized.financial_auditor.context.tagged.resolve import resolve_filing
from tests.financial_auditor.context.tagged.trees import PERIOD_END, PRIOR_END, SHARES, make_tree

IS = "income_statement"
PRETAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"


def income_tree(markdown="| Revenues | 1,000 |"):
    rows = [("Revenues", {PERIOD_END: 1000, PRIOR_END: 900}), ("OperatingIncomeLoss", {PERIOD_END: 300, PRIOR_END: 250}),
            (PRETAX, 280), ("IncomeTaxExpenseBenefit", 70), ("NetIncomeLoss", 210),
            ("WeightedAverageNumberOfDilutedSharesOutstanding", 50, SHARES)]
    calcs = [("NetIncomeLoss", PRETAX, 1.0), ("NetIncomeLoss", "IncomeTaxExpenseBenefit", -1.0)]
    return make_tree({IS: rows}, calcs=calcs, chunk_markdown={IS: markdown})


def extraction(tree=None):
    tree = tree or income_tree()
    tree.fiscal_year = 2031
    results = resolve_filing(tree, (PERIOD_END, PRIOR_END))
    return to_extraction_result(results, tree, 2031, [2029, 2030, 2031])


class AdapterTests(unittest.TestCase):
    def test_values_land_in_millions_by_fiscal_year(self):
        result = extraction()
        self.assertEqual(result.annual[2031]["revenue"], 1000.0)
        self.assertEqual(result.annual[2030]["revenue"], 900.0)
        self.assertEqual(result.annual[2031]["pretax_income"], 280.0)

    def test_diluted_shares_sit_where_the_auditor_reads_them(self):
        result = extraction()
        self.assertEqual(result.annual[2031]["diluted_weighted_shares"], 50.0)
        self.assertEqual(result.balance[2031]["weighted_diluted_shares"], 50.0)

    def test_provenance_carries_status_source_reason_and_chunks(self):
        entry = extraction().field_provenance["FY2031.revenue"]
        self.assertEqual((entry["status"], entry["source"], entry["statement"]), ("picked", "tag", IS))
        self.assertEqual(entry["chunk_id"], IS)
        self.assertEqual(entry["filing_year"], 2031)

    def test_a_gap_leaves_the_key_out_lists_it_missing_and_keeps_its_reason(self):
        tree = make_tree({IS: [("CostOfRevenue", 600), ("OperatingIncomeLoss", 300)]})
        result = extraction(tree)
        self.assertNotIn("revenue", result.annual.get(2031, {}))
        self.assertIn("FY2031.revenue", result.missing_fields)
        self.assertEqual(result.field_provenance["FY2031.revenue"]["status"], "gap: no tag")

    def test_tool_kwargs_have_the_auditor_shape(self):
        kwargs = extraction().to_tool_kwargs()
        self.assertEqual(set(kwargs), {"annual_financials", "balance_sheet", "prior_balance_sheet"})
        self.assertEqual(kwargs["balance_sheet"]["fiscal_year"], 2031)

    def test_citations_and_clean_tables_come_from_the_statement_chunks(self):
        result = extraction()
        self.assertEqual([c["chunk_id"] for c in result.citations], [IS])
        self.assertIn("Revenues", result.clean_tables.get(IS, "Revenues"))


class FiscalYearTests(unittest.TestCase):
    def test_a_twelve_month_period_ending_mid_year_is_no_fiscal_year_and_shifts_none(self):
        tree = SimpleNamespace(periods=("2026-06-30", "2025-06-30", "2024-09-30", "2024-06-30"))
        self.assertEqual(year_of_period(tree, 2026), {"2026-06-30": 2026, "2025-06-30": 2025, "2024-06-30": 2024})

    def test_fifty_two_and_fifty_three_week_years_map_by_distance(self):
        tree = SimpleNamespace(periods=("2026-01-25", "2025-01-26", "2024-01-28"))
        self.assertEqual(year_of_period(tree, 2026), {"2026-01-25": 2026, "2025-01-26": 2025, "2024-01-28": 2024})


class DoorTests(unittest.TestCase):
    def test_extract_tagged_resolves_the_stored_filing(self):
        tree = income_tree()
        with patch.object(tagged, "load_tree", return_value=tree) as load:
            result = tagged.extract_tagged("EXCO", 2031)
        self.assertEqual(load.call_args_list[0].args, ("EXCO", 2031))
        self.assertEqual(result.annual[2031]["revenue"], 1000.0)

    def test_a_filing_with_no_facts_is_all_gaps(self):
        with patch.object(tagged, "load_tree", return_value=None):
            result = tagged.extract_tagged("EXCO", 2031)
        self.assertEqual(result.annual, {})
        self.assertIn("FY2031.revenue", result.missing_fields)


if __name__ == "__main__":
    unittest.main()
