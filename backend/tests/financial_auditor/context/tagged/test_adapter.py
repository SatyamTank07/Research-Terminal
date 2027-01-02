"""The adapter: resolved fields fill the same ExtractionResult the Auditor reads from the names extractor."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.agents.specialized.financial_auditor.context import tagged
from app.agents.specialized.financial_auditor.context.extract import NO_ROW, ExtractionResult
from app.agents.specialized.financial_auditor.context.tagged.adapter import finish, to_extraction_result, year_of_period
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


def debt_extraction(extractor="tagged", short_status="gap: ambiguous"):
    """FY2031 with long-term debt read and short-term debt not stored, its provenance status `short_status`."""
    result = ExtractionResult(fiscal_year=2031, extractor=extractor)
    for year in (2030, 2031):
        result.balance[year] = {"cash_and_equivalents": 50.0, "stockholders_equity": 400.0, "long_term_debt": 120.0}
        result.field_provenance[f"FY{year}.short_term_debt"] = {"status": short_status, "filing_year": 2031}
        result.field_provenance[f"FY{year}.long_term_debt"] = {"status": "picked", "filing_year": 2031}
    return result


class UnreadableDebtTests(unittest.TestCase):
    def test_a_debt_gap_reaches_the_audit_as_unknown(self):
        result = debt_extraction()
        self.assertEqual(result.unreadable_debt(2031), ["short_term_debt"])
        self.assertIn("short_term_debt", result.to_balance_sheet_input())
        self.assertIsNone(result.to_balance_sheet_input()["short_term_debt"])
        self.assertIsNone(result.to_prior_balance_sheet_input()["short_term_debt"])
        self.assertEqual(result.to_balance_sheet_input()["long_term_debt"], 120.0)

    def test_a_debt_gap_is_a_listed_missing_field_with_a_warning(self):
        result = finish(debt_extraction(), [2031], [])
        self.assertIn("FY2031.balance_sheet.short_term_debt", result.missing_fields)
        self.assertIn("FY2031: short-term-debt could not be read or confirmed (gap: ambiguous); total and net debt are "
                      "unknown, not counted as $0.", result.warnings)

    def test_debt_not_reported_is_no_gap(self):
        result = debt_extraction(short_status="not reported")
        self.assertEqual(result.unreadable_debt(2031), [])
        self.assertNotIn("short_term_debt", result.to_balance_sheet_input())

    def test_a_debt_line_the_row_names_did_not_find_is_unknown_too(self):
        result = debt_extraction(extractor="names", short_status=NO_ROW)
        self.assertEqual(result.unreadable_debt(2031), ["short_term_debt"])
        self.assertIsNone(result.to_balance_sheet_input()["short_term_debt"])


def securities_extraction(status="gap: ambiguous", minority="not reported"):
    """FY2031 with short-term investments 50 and an investment line of 80 that does not say what it holds."""
    rows = [("CashAndCashEquivalentsAtCarryingValue", 30.0), ("ShortTermInvestments", 50.0), ("LongTermInvestments", 80.0),
            ("Assets", 160.0)]
    tree = make_tree({IS: [("Revenues", 1000)], "balance_sheet": rows}, calcs=[("Assets", name, 1.0) for name, _ in rows[:-1]])
    tree.fiscal_year = 2031
    result = ExtractionResult(fiscal_year=2031, extractor="tagged")
    result.balance[2031] = {"cash_and_equivalents": 30.0, "stockholders_equity": 400.0}
    result.field_provenance["FY2031.marketable_securities"] = {"status": status, "filing_year": 2031}
    result.field_provenance["FY2031.noncontrolling_interests"] = {"status": minority, "filing_year": 2031}
    return finish(result, [2031], [tree])


class UnreadSecuritiesAndMinorityTests(unittest.TestCase):
    MISSING = "FY2031.balance_sheet.marketable_securities"

    def test_the_clear_line_counts_and_the_other_is_named(self):
        result = securities_extraction()
        record = result.to_balance_sheet_input()
        self.assertEqual(record["marketable_securities"], 50.0)
        self.assertEqual([(part["amount"], part["at_least"]) for part in record["uncounted_securities"]], [(80.0, False)])
        self.assertIn(self.MISSING, result.missing_fields)
        (warning,) = [w for w in result.warnings if "marketable securities" in w]
        self.assertIn("$50.0M is counted", warning)
        self.assertIn("($80.0M)", warning)
        self.assertNotIn("marketable_securities", result.balance[2031])  # the field itself stays a gap

    def test_a_pick_the_review_did_not_confirm_is_named_and_not_counted(self):
        record = securities_extraction("gap: low confidence").to_balance_sheet_input()
        self.assertEqual(record["marketable_securities"], 0.0)
        self.assertEqual([part["amount"] for part in record["uncounted_securities"]], [50.0, 80.0])

    def test_securities_not_reported_leave_nothing_out(self):
        result = securities_extraction("not reported")
        self.assertNotIn("uncounted_securities", result.to_balance_sheet_input())
        self.assertNotIn(self.MISSING, result.missing_fields)

    def test_an_unread_minority_interest_is_a_named_gap(self):
        result = securities_extraction(minority="gap: low confidence")
        self.assertTrue(result.to_balance_sheet_input()["unread_noncontrolling_interests"])
        self.assertIn("FY2031.balance_sheet.noncontrolling_interests", result.missing_fields)
        self.assertNotIn("unread_noncontrolling_interests", securities_extraction().to_balance_sheet_input())


def unclassified_debt(short_status, long_status, filing_year=2031):
    """FY2031 from a balance sheet with no current section (notes payable 1,600 and a finance arm's debt 500)."""
    rows = [("AccountsPayableCurrentAndNoncurrent", 150.0), ("NotesPayable", 1600.0), ("exco:FinancialServicesDebt", 500.0),
            ("Liabilities", 2250.0)]
    tree = make_tree({IS: [("Revenues", 1000)], "balance_sheet": rows}, calcs=[("Liabilities", name, 1.0) for name, _ in rows[:-1]])
    tree.fiscal_year = 2031
    result = ExtractionResult(fiscal_year=2031, extractor="tagged")
    result.balance[2031] = {"cash_and_equivalents": 50.0, "stockholders_equity": 400.0}
    for name, status in (("short_term_debt", short_status), ("long_term_debt", long_status)):
        result.field_provenance[f"FY2031.{name}"] = {"status": status, "filing_year": filing_year}
        if status == "picked":
            result.balance[2031][name] = 500.0
    return finish(result, [2031], [tree])


class DebtTotalWithoutItsSplitTests(unittest.TestCase):
    def test_the_total_reaches_the_audit_and_the_split_stays_a_named_gap(self):
        for short, long in (("gap: ambiguous", "gap: ambiguous"), ("picked", "gap: low confidence")):
            result = unclassified_debt(short, long)
            record = result.to_balance_sheet_input()
            self.assertEqual(record["total_debt"], 2100.0)
            for name in ("short_term_debt", "long_term_debt"):  # a part read alone would state the other one
                self.assertIsNone(record[name])
                self.assertIn(f"FY2031.balance_sheet.{name}", result.missing_fields)
            self.assertIn("FY2031: long-term-debt could not be read or confirmed (" + long + "); the balance sheet has no "
                          "current section, so total debt ($2,100.0M) is the sum of its debt lines.", result.warnings)
            self.assertEqual(result.field_provenance["FY2031.total_debt"]["concepts"],
                             ["us-gaap:NotesPayable", "exco:FinancialServicesDebt"])

    def test_a_doubt_about_the_total_is_kept_in_its_record(self):
        rows = [("AccountsPayableCurrentAndNoncurrent", 150.0), ("exco:DebtAndFinanceLeases", 1600.0), ("Liabilities", 1750.0)]
        tree = make_tree({IS: [("Revenues", 1000)], "balance_sheet": rows},
                         calcs=[("Liabilities", name, 1.0) for name, _ in rows[:-1]])
        tree.fiscal_year = 2031
        result = ExtractionResult(fiscal_year=2031, extractor="tagged")
        result.balance[2031] = {"cash_and_equivalents": 50.0, "stockholders_equity": 400.0}
        for name in ("short_term_debt", "long_term_debt"):
            result.field_provenance[f"FY2031.{name}"] = {"status": "gap: ambiguous", "filing_year": 2031}
        entry = finish(result, [2031], [tree]).field_provenance["FY2031.total_debt"]
        self.assertIn("includes finance leases; no lease amount tagged", entry["caution"])
        self.assertNotIn("caution", unclassified_debt("gap: ambiguous", "gap: ambiguous").field_provenance["FY2031.total_debt"])

    def test_no_total_is_added_when_both_parts_are_read(self):
        self.assertNotIn("total_debt", unclassified_debt("picked", "picked").to_balance_sheet_input())

    def test_a_line_in_a_broken_check_or_from_another_filing_leaves_the_total_unknown(self):
        self.assertNotIn("total_debt", unclassified_debt("gap: ambiguous", "gap: maths broke").to_balance_sheet_input())
        self.assertNotIn("total_debt", unclassified_debt("gap: ambiguous", "gap: ambiguous", 2030).to_balance_sheet_input())


def income_extraction(statuses):
    """FY2029-2031 with every required annual line but operating income; its status per year from `statuses`."""
    result = ExtractionResult(fiscal_year=2031, extractor="tagged")
    for year in (2029, 2030, 2031):
        result.annual[year] = {"revenue": 100.0, "net_income": 10.0, "operating_cash_flow": 20.0,
                               "capital_expenditures": 5.0}
        status = statuses.get(year, "picked")
        if status == "picked":
            result.annual[year]["operating_income"] = 15.0
        result.field_provenance[f"FY{year}.operating_income"] = {"status": status, "filing_year": 2031}
    return result


class OperatingIncomeWindowTests(unittest.TestCase):
    def test_an_unprinted_operating_income_line_keeps_the_window_and_is_listed(self):
        result = finish(income_extraction({2029: "not reported", 2030: "not reported", 2031: "not reported"}),
                        [2029, 2030, 2031], [])
        self.assertEqual(result.years, [2029, 2030, 2031])
        self.assertIn("FY2031.operating_income", result.missing_fields)

    def test_an_unreadable_operating_income_is_still_required(self):
        result = finish(income_extraction({2031: "gap: ambiguous"}), [2029, 2030, 2031], [])
        self.assertEqual(result.years, [])
        self.assertIn("FY2031.operating_income", result.missing_fields)

    def test_an_older_year_without_it_ends_the_window_when_the_latest_prints_it(self):
        result = finish(income_extraction({2029: "gap: no tag"}), [2029, 2030, 2031], [])
        self.assertEqual(result.years, [2030, 2031])
        self.assertIn("FY2029 excluded from the audit window (missing: operating_income).", result.warnings)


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
