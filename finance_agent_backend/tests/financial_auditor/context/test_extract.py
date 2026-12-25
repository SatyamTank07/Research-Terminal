"""Unit tests for deterministic line-item extraction from parsed statement tables.

Validates:
1. Statement tables parse into aligned fiscal periods (parser itself: tests/test_financial_tables.py).
2. TSLA FY2025 line items, including the fields the LLM previously dropped
   (short-term investments, gross profit, D&A, SBC, pretax/tax, current assets/liabilities).
3. Share counts: weighted diluted (income statement) and period-end (equity caption), thousands -> millions.
4. Debt classification around the "Total current liabilities" subtotal.
5. Latest Filing Precedence cross-filing differences (identity checks: statement_integrity tests).
6. A second filer vocabulary (AAPL-style) to guard against overfitting.
7. Clean statement rendering.
"""

import re
import unittest
from unittest.mock import patch

from app.agents.specialized.financial_auditor.agent_financial_auditor import FinancialAuditorAgent, build_audit_from_inputs
from app.agents.specialized.financial_auditor.context.extract import (
    ExtractionResult,
    INCOME_STATEMENT_SYNONYMS,
    build_note_grids,
    build_statement_grids,
    extract_audit_inputs,
)
from app.agents.specialized.financial_auditor.modules.statement_integrity import (
    assess_statement_integrity,
    summarize_for_judge,
)
from tests.statement_fixtures import (
    TSLA_FY2025_INCOME_STATEMENT,
    aapl_payloads,
    tsla_payloads,
)


class TestTeslaExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025])

    def test_01_contiguous_window(self):
        self.assertEqual(self.result.years, [2023, 2024, 2025])
        self.assertEqual(self.result.missing_fields, [])

    def test_02_income_statement_fields(self):
        fy25 = self.result.annual[2025]
        self.assertEqual(fy25["revenue"], 94827.0)
        self.assertEqual(fy25["cost_of_revenue"], 77733.0)
        self.assertEqual(fy25["gross_profit"], 17094.0)
        self.assertEqual(fy25["operating_expenses"], 12739.0)
        self.assertEqual(fy25["operating_income"], 4355.0)
        self.assertEqual(fy25["pretax_income"], 5278.0)
        self.assertEqual(fy25["income_tax_expense"], 1423.0)
        self.assertEqual(fy25["net_income_total"], 3855.0)
        self.assertEqual(fy25["net_income"], 3794.0)  # attributable to common stockholders
        self.assertEqual(fy25["diluted_weighted_shares"], 3528.0)
        self.assertEqual(self.result.annual[2023]["income_tax_expense"], -5001.0)
        self.assertEqual(self.result.annual[2023]["net_income"], 14997.0)

    def test_02b_interest_expense_is_positive_gross_cost(self):
        self.assertEqual(self.result.annual[2025]["interest_expense"], 338.0)  # presented as ( 338 )
        self.assertEqual(self.result.annual[2023]["interest_expense"], 156.0)
        record = next(r for r in self.result.to_annual_inputs() if r["fiscal_year"] == 2025)
        self.assertEqual(record["interest_expense"], 338.0)
        audit = build_audit_from_inputs(self.result.to_tool_kwargs())
        self.assertEqual(audit["multi_year_history"][-1]["interest_expense"], 338.0)
        self.assertIsNotNone(audit["balance_sheet"]["prior_total_debt"])

    def test_02c_interest_expense_label_screen(self):
        patterns = [re.compile(p) for p in INCOME_STATEMENT_SYNONYMS["interest_expense"]]
        matches = lambda label: any(p.search(label) for p in patterns)
        self.assertTrue(matches("interest expense"))
        self.assertTrue(matches("interest and debt expense"))
        for label in ("interest expense, net", "interest income", "interest and other income (expense), net"):
            self.assertFalse(matches(label), label)

    def test_03_cash_flow_fields(self):
        fy25 = self.result.annual[2025]
        self.assertEqual(fy25["depreciation_amortization"], 6148.0)
        self.assertEqual(fy25["stock_based_compensation"], 2825.0)
        self.assertEqual(fy25["deferred_income_taxes"], 123.0)
        self.assertEqual(fy25["operating_cash_flow"], 14747.0)
        self.assertEqual(fy25["capital_expenditures"], 8527.0)
        self.assertEqual(self.result.annual[2024]["capital_expenditures"], 11342.0)

    def test_04_balance_sheet_fields(self):
        bs = self.result.to_balance_sheet_input()
        self.assertEqual(bs["cash_and_equivalents"], 16513.0)
        self.assertEqual(bs["marketable_securities"], 27546.0)
        self.assertEqual(bs["short_term_debt"], 1640.0)
        self.assertEqual(bs["long_term_debt"], 6736.0)
        self.assertEqual(bs["stockholders_equity"], 82137.0)
        self.assertEqual(bs["current_assets"], 68642.0)
        self.assertEqual(bs["current_liabilities"], 31714.0)
        self.assertEqual(bs["total_assets"], 137806.0)
        self.assertEqual(bs["weighted_diluted_shares"], 3528.0)
        self.assertEqual(bs["period_end_shares_outstanding"], 3751.0)
        self.assertEqual(bs["noncontrolling_interests"], 728.0)  # 670 equity NCI + 58 redeemable

        prior = self.result.to_prior_balance_sheet_input()
        self.assertEqual(prior["fiscal_year"], 2024)
        self.assertEqual(prior["marketable_securities"], 20424.0)
        self.assertEqual(prior["stockholders_equity"], 72913.0)

        annual = {r["fiscal_year"]: r for r in self.result.to_annual_inputs()}
        self.assertEqual(annual[2024]["period_end_shares_outstanding"], 3216.0)
        self.assertEqual(annual[2025]["accounts_payable"], 13371.0)
        self.assertNotIn("accounts_receivable", annual[2023])

    def test_06_baseline_audit_matches_filing(self):
        audit = build_audit_from_inputs(self.result.to_tool_kwargs())
        bs = audit["balance_sheet"]
        self.assertEqual(bs["total_liquid_cash"], 44059.0)
        self.assertEqual(bs["net_debt"], -35683.0)
        self.assertEqual(bs["valuation_shares_outstanding"], 3751.0)
        self.assertEqual(bs["share_count_source"], "period_end_basic_exceeds_weighted_diluted")
        prof = audit["profitability_and_return_ratios"]
        self.assertAlmostEqual(prof["effective_tax_rate_pct"], 26.96, places=2)
        self.assertEqual(prof["capital_basis"], "average")
        self.assertAlmostEqual(prof["roic_pct"], 6.99, places=2)
        self.assertAlmostEqual(prof["roe_pct"], 4.89, places=2)
        solv = audit["solvency_and_liquidity_ratios"]
        self.assertEqual(solv["ebitda"], 10503.0)
        self.assertAlmostEqual(solv["net_debt_to_ebitda"], -3.40, places=2)
        self.assertAlmostEqual(solv["current_ratio"], 2.16, places=2)
        self.assertAlmostEqual(audit["multi_year_history"][-1]["gross_margin_pct"], 18.03, places=2)

    def test_07_clean_tables_and_citations(self):
        self.assertIn("| Total revenues | 94,827 | 97,690 | 96,773 |", self.result.clean_tables["income_statement"])
        self.assertIn("FY2025", self.result.clean_tables["balance_sheet"])
        self.assertEqual({c["chunk_id"] for c in self.result.citations}, {"tsla-is", "tsla-bs", "tsla-cf"})


class TestNoOperatingIncomeLine(unittest.TestCase):
    """The names extractor cannot tell a line it missed from one the filing does not print: operating income stays
    required, so the year leaves the window and the audit takes its fallback."""

    def test_a_missing_operating_income_leaves_the_window_empty(self):
        payloads = tsla_payloads()
        for table in payloads["income_statement"]:
            table["table_markdown"] = "\n".join(line for line in table["table_markdown"].split("\n")
                                                if not line.startswith("| Income from operations"))
        result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2023, 2024, 2025])

        self.assertEqual(result.years, [])
        self.assertIn("FY2025.operating_income", result.missing_fields)
        self.assertFalse(assess_statement_integrity(result).is_usable)


class TestCrossFilingDifferences(unittest.TestCase):
    def test_01_latest_filing_precedence_and_restatement_candidates(self):
        payloads = tsla_payloads()
        older_is = TSLA_FY2025_INCOME_STATEMENT.replace("|  | 2025 | 2024 | 2023 |",
                                                        "|  | 2024 | 2023 | 2022 |")
        # Prior filing reported FY2024 revenue differently (simulated reclassification).
        older_is = older_is.replace("| Total revenues | 94,827 | 97,690 |", "| Total revenues | 97,000 | 97,690 |")
        payloads["income_statement"].append({"chunk_id": "tsla-is-2024", "fiscal_year": 2024,
                                             "statement_type": "income_statement", "table_markdown": older_is})
        result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2023, 2024, 2025])
        self.assertEqual(result.annual[2024]["revenue"], 97690.0)  # latest filing wins
        diffs = [d for d in result.cross_filing_differences if d["field"] == "revenue" and d["fiscal_year"] == 2024]
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0]["older_value"], 97000.0)
        self.assertEqual(diffs[0]["older_filing_year"], 2024)

    def test_03_missing_required_row_is_reported(self):
        payloads = tsla_payloads()
        payloads["cash_flow"] = []
        result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2023, 2024, 2025])
        self.assertIn("FY2025.operating_cash_flow", result.missing_fields)


AMZN_STYLE_INCOME = """| Col_1 | 2023 | Col_3 | 2024 | Col_5 | 2025 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Total net sales | 574,785 |  | 637,959 |  | 716,924 |
| Operating income | 36,852 |  | 68,593 |  | 79,975 |
| Income (loss) before income taxes | 37,557 |  | 68,614 |  | 97,311 |
| Provision for income taxes | ( 7,120 ) |  | ( 9,265 ) |  | ( 19,087 ) |
| Equity-method investment activity, net of tax | ( 12 ) |  | ( 101 ) |  | ( 554 ) |
| Net income | 30,425 |  | 59,248 |  | 77,670 |
| Weighted-average shares used in computation of earnings per share: |  |  |  |  |  |
| Diluted | 10,492 |  | 10,721 |  | 10,827 |"""

AMZN_STYLE_BALANCE = """| Col_1 | December 31, 2024 | Col_3 | December 31, 2025 |
| :--- | :--- | :--- | :--- |
| ASSETS |  |  |  |
| Cash and cash equivalents | 78,779 |  | 86,810 |
| Marketable securities | 22,423 |  | 36,219 |
| Total current assets | 190,867 |  | 229,083 |
| Total assets | 624,894 |  | 818,042 |
| LIABILITIES AND STOCKHOLDERS’ EQUITY |  |  |  |
| Accounts payable | 94,363 |  | 121,909 |
| Total current liabilities | 179,431 |  | 218,005 |
| Long-term lease liabilities | 78,277 |  | 87,339 |
| Long-term debt | 52,623 |  | 65,648 |
| Other long-term liabilities | 28,593 |  | 35,985 |
| Commitments and contingencies (Note 7) |  |  |  |
| Stockholders’ equity |  |  |  |
| Common stock ($0.01 par value; 100,000 shares authorized; 11,108 and 11,246 shares issued; 10,593 and 10,731 shares outstanding) | 111 |  | 112 |
| Total stockholders’ equity | 285,970 |  | 411,065 |
| Total liabilities and stockholders’ equity | 624,894 |  | 818,042 |"""

AMZN_STYLE_CASH_FLOW = """| Col_1 | 2023 | Col_3 | 2024 | Col_5 | 2025 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Net income | 30,425 |  | 59,248 |  | 77,670 |
| Net cash provided by (used in) operating activities | 84,946 |  | 115,877 |  | 139,514 |
| Purchases of property and equipment | ( 52,729 ) |  | ( 83,004 ) |  | ( 128,320 ) |"""


class TestLayoutVariants(unittest.TestCase):
    """Ascending period columns, benefit-positive tax presentation, no 'Total liabilities' subtotal."""

    @classmethod
    def setUpClass(cls):
        payloads = {
            "income_statement": [{"chunk_id": "is", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_INCOME}],
            "balance_sheet": [{"chunk_id": "bs", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_BALANCE}],
            "cash_flow": [{"chunk_id": "cf", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_CASH_FLOW}],
        }
        cls.result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2023, 2024, 2025])

    def test_01_tax_sign_oriented_by_identity(self):
        self.assertEqual(self.result.annual[2025]["income_tax_expense"], 19087.0)
        self.assertEqual(self.result.annual[2023]["income_tax_expense"], 7120.0)
        self.assertTrue(any("benefit-positive" in w for w in self.result.warnings))
        audit = build_audit_from_inputs(self.result.to_tool_kwargs())
        self.assertAlmostEqual(audit["profitability_and_return_ratios"]["effective_tax_rate_pct"], 19.61, places=2)
        self.assertNotIn("TAX_ANOMALY", {f["code"] for f in audit["forensic_findings"]})

    def test_02_debt_without_total_liabilities_row(self):
        bs = self.result.to_balance_sheet_input()
        self.assertIsNone(bs["short_term_debt"])  # no row found: unknown, not 0
        self.assertEqual(bs["long_term_debt"], 65648.0)  # lease liabilities are not debt
        self.assertEqual(bs["marketable_securities"], 36219.0)
        self.assertEqual(bs["period_end_shares_outstanding"], 10731.0)  # ascending columns -> FY2025 second
        self.assertEqual(self.result.to_prior_balance_sheet_input()["long_term_debt"], 52623.0)


# AMZN FY2025 debt note: the current portion sits in "Accrued expenses and other" on the balance sheet.
AMZN_DEBT_NOTE = """| | December 31, | |
| | 2024 | 2025 |
| :--- | :--- | :--- |
| Total face value of long-term debt | 58,000 | 68,836 |
| Unamortized discount and issuance costs, net | ( 360 ) | ( 440 ) |
| Less: current portion of long-term debt | ( 5,017 ) | ( 2,748 ) |
| Long-term debt | $ 52,623 | $ 65,648 |"""


def _amzn_style(debt_notes, filing_year=2025):
    payloads = {
        "income_statement": [{"chunk_id": "is", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_INCOME}],
        "balance_sheet": [{"chunk_id": "bs", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_BALANCE}],
        "cash_flow": [{"chunk_id": "cf", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_CASH_FLOW}],
    }
    notes = build_note_grids(
        [{"chunk_id": "note", "fiscal_year": filing_year, "table_markdown": md} for md in debt_notes]
    )
    return extract_audit_inputs(build_statement_grids(payloads), 2025, [2023, 2024, 2025], debt_notes=notes)


class TestDebtWithoutARow(unittest.TestCase):
    """No debt row in the balance sheet: a named gap, unless the filing's tags report none."""

    ENTRY = "FY2025.balance_sheet.short_term_debt"

    def settled(self, status=None, value=None, tagged=True):
        """The reading with no current debt row, after the tags' word on it."""
        tags = ExtractionResult(fiscal_year=2025, extractor="tagged")
        tags.balance[2025] = {} if value is None else {"short_term_debt": value}
        tags.field_provenance["FY2025.short_term_debt"] = {"status": status}
        result = _amzn_style([])
        result.settle_missing_rows(tags if tagged else None)
        return result

    def test_it_is_a_named_gap_without_tags_or_when_they_do_not_report_none(self):
        for case in ({"tagged": False}, {"status": "gap: ambiguous"}, {"status": "picked", "value": 700.0}, {}):
            result = self.settled(**case)
            self.assertIsNone(result.to_balance_sheet_input()["short_term_debt"], case)  # never the tags' 700
            self.assertEqual(result.to_balance_sheet_input()["long_term_debt"], 65648.0)
            self.assertIn(self.ENTRY, result.missing_fields)
            self.assertTrue(any("no short-term-debt row was found" in w for w in result.warnings))
            self.assertIsNone(build_audit_from_inputs(result.to_tool_kwargs())["balance_sheet"]["net_debt"])

    def test_it_is_zero_when_the_tags_report_none(self):
        for case in ({"status": "picked", "value": 0.0}, {"status": "not reported"}):
            result = self.settled(**case)
            self.assertEqual(result.to_balance_sheet_input()["short_term_debt"], 0.0)
            self.assertNotIn(self.ENTRY, result.missing_fields)
            self.assertIsNone(result.to_prior_balance_sheet_input()["short_term_debt"])  # the tags spoke of 2025 only

    def test_a_printed_dash_is_none_reported(self):
        printed = AMZN_STYLE_BALANCE.replace("| Total current liabilities", "| Short-term debt | — |  | — |\n| Total current liabilities")
        payloads = {"balance_sheet": [{"chunk_id": "bs", "fiscal_year": 2025, "table_markdown": printed}]}
        result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2024, 2025])
        self.assertEqual((result.unreadable_debt(2025), result.balance[2025]["short_term_debt"]), ([], 0.0))

    def test_the_agent_asks_the_tags_it_has_read(self):
        tables = {"income_statement": [{"chunk_id": "is", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_INCOME}],
                  "balance_sheet": [{"chunk_id": "bs", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_BALANCE}]}
        tags = ExtractionResult(fiscal_year=2025, extractor="tagged")
        tags.field_provenance["FY2025.short_term_debt"] = {"status": "not reported", "filing_year": 2025}
        with patch.object(FinancialAuditorAgent, "_extract_tagged", return_value=tags):
            reading, _ = FinancialAuditorAgent._parse(tables, [], [], "TEST", 2025, [2024, 2025])
        self.assertEqual((reading.extractor, reading.unreadable_debt(2025)), ("names", []))

    def test_securities_without_a_row_are_named_unless_the_tags_report_none(self):
        payloads = {"balance_sheet": [{"chunk_id": "bs", "fiscal_year": 2025, "table_markdown":
                                       AMZN_STYLE_BALANCE.replace("| Marketable securities |", "| Other holdings |")}]}
        for status, counted_out in (("gap: ambiguous", True), ("not reported", False)):
            tags = ExtractionResult(fiscal_year=2025, extractor="tagged")
            tags.field_provenance["FY2025.marketable_securities"] = {"status": status}
            result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2024, 2025])
            result.settle_missing_rows(tags)
            record = result.to_balance_sheet_input()
            self.assertEqual(record["marketable_securities"], 0.0)
            self.assertEqual("uncounted_securities" in record, counted_out)
            self.assertEqual("FY2025.balance_sheet.marketable_securities" in result.missing_fields, counted_out)
            self.assertEqual(any("liquid cash and net debt leave out" in w for w in result.warnings), counted_out)

    def test_an_older_filings_row_does_not_stand_in_for_the_newest_filing(self):
        older = AMZN_STYLE_BALANCE.replace("| Total current liabilities", "| Short-term debt | 900 |  | 900 |\n| Total current liabilities")
        self.assertNotEqual(older, AMZN_STYLE_BALANCE)
        payloads = {"balance_sheet": [{"chunk_id": "new", "fiscal_year": 2025, "table_markdown": AMZN_STYLE_BALANCE},
                                      {"chunk_id": "old", "fiscal_year": 2024, "table_markdown": older}]}
        result = extract_audit_inputs(build_statement_grids(payloads), 2025, [2024, 2025])
        self.assertEqual(result.unreadable_debt(2025), ["short_term_debt"])
        self.assertFalse([d for d in result.cross_filing_differences if d["field"] == "short_term_debt"])


class TestCurrentDebtFromTheDebtNote(unittest.TestCase):
    """A balance sheet with no current debt row takes the current portion of long-term debt from its debt note."""

    def test_01_the_current_portion_is_added_for_both_balance_sheet_years(self):
        result = _amzn_style([AMZN_DEBT_NOTE])
        self.assertEqual(result.balance[2025]["short_term_debt"], 2748.0)
        self.assertEqual(result.balance[2024]["short_term_debt"], 5017.0)
        self.assertEqual(result.balance[2025]["long_term_debt"], 65648.0)
        self.assertEqual(
            result.field_provenance["FY2025.short_term_debt"],
            {"statement": "debt_note", "labels": ["Less: current portion of long-term debt"],
             "chunk_id": "note", "filing_year": 2025},
        )

    def test_02_a_note_that_does_not_tie_out_adds_nothing(self):
        other = AMZN_DEBT_NOTE.replace("$ 65,648", "$ 60,000").replace("$ 52,623", "$ 50,000")
        result = _amzn_style([other])
        self.assertEqual(result.unreadable_debt(2025), ["short_term_debt"])
        self.assertEqual(result.unreadable_debt(2024), ["short_term_debt"])

    def test_03_the_tying_note_is_found_among_other_tables(self):
        leases = "| | 2025 | 2024 |\n| :--- | :--- | :--- |\n| Current portion of long-term debt | 71 | 113 |\n" \
                 "| Long-term debt, net of current portion | 152 | 222 |"
        self.assertEqual(_amzn_style([leases, AMZN_DEBT_NOTE]).balance[2025]["short_term_debt"], 2748.0)

    def test_04_a_note_from_another_filing_is_not_used(self):
        self.assertEqual(_amzn_style([AMZN_DEBT_NOTE], filing_year=2024).unreadable_debt(2025), ["short_term_debt"])

    def test_05_a_balance_sheet_current_debt_row_is_kept(self):
        notes = build_note_grids([{"chunk_id": "note", "fiscal_year": 2025, "table_markdown": AMZN_DEBT_NOTE}])
        result = extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025], debt_notes=notes)
        self.assertEqual(result.balance[2025]["short_term_debt"], 1640.0)
        self.assertEqual(result.field_provenance["FY2025.short_term_debt"]["statement"], "balance_sheet")


def _tsla_debt_table(debt, leases):
    """TSLA's debt table as of one year-end: columns are Current and Long-Term, not years."""
    return ("| Col_1 | Net Carrying Value | Col_3 | Unpaid Principal Balance |\n| :--- | :--- | :--- | :--- |\n"
            "| | Current | | Long-Term |\n"
            f"| Total debt | {debt[0]:,} | | {debt[1]:,} | | $ | 8,177 |\n"
            f"| Finance leases | {leases[0]:,} | | {leases[1]:,} |\n"
            f"| Total debt and finance leases | $ | {debt[0] + leases[0]:,} | | $ | {debt[1] + leases[1]:,} |")


TSLA_DEBT_2025 = _tsla_debt_table((1569, 6584), (71, 152))
TSLA_DEBT_2024 = _tsla_debt_table((2343, 5535), (113, 222))


def _tsla(debt_notes):
    notes = build_note_grids([{"chunk_id": f"note{i}", "fiscal_year": 2025, "table_markdown": md}
                              for i, md in enumerate(debt_notes)])
    return extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025], debt_notes=notes)


class TestFinanceLeasesSplitOutOfDebt(unittest.TestCase):
    """Debt lines that merge finance leases take debt alone from the debt table that ties out to them."""

    def test_01_both_years_take_debt_without_finance_leases(self):
        result = _tsla([TSLA_DEBT_2025, TSLA_DEBT_2024])
        self.assertEqual((result.balance[2025]["short_term_debt"], result.balance[2025]["long_term_debt"]), (1569.0, 6584.0))
        self.assertEqual((result.balance[2024]["short_term_debt"], result.balance[2024]["long_term_debt"]), (2343.0, 5535.0))
        self.assertEqual(
            result.field_provenance["FY2025.long_term_debt"],
            {"statement": "debt_note", "labels": ["Total debt"], "chunk_id": "note0", "filing_year": 2025},
        )
        self.assertFalse(any("finance leases" in w for w in result.warnings))

    def test_02_a_table_that_does_not_tie_out_changes_nothing_and_warns(self):
        result = _tsla([_tsla_debt_table((1500, 6500), (71, 152))])
        self.assertEqual((result.balance[2025]["short_term_debt"], result.balance[2025]["long_term_debt"]), (1640.0, 6736.0))
        self.assertIn("FY2025: debt lines include finance leases and no debt note splits them out.", result.warnings)

    def test_03_without_a_debt_table_the_merged_lines_stay_and_warn(self):
        result = _tsla([])
        self.assertEqual(result.balance[2025]["long_term_debt"], 6736.0)
        self.assertIn("FY2025: debt lines include finance leases and no debt note splits them out.", result.warnings)


def _period_end_shares(balance_markdown, year):
    grids = build_statement_grids({"balance_sheet": [{"chunk_id": "bs", "fiscal_year": year, "table_markdown": balance_markdown}]})
    return {y: bs.get("period_end_shares_outstanding") for y, bs in extract_audit_inputs(grids, year).balance.items()}


class TestPeriodEndShareCaptions(unittest.TestCase):
    """The common stock caption, in each way filers word the period-end share count."""

    def test_01_one_count_per_date(self):
        # NVDA FY2026: each count is followed by its own date.
        caption = ("Common stock, $0.001 par value; 80,000 shares authorized; 24,304 shares issued and outstanding "
                   "as of January 25, 2026; 24,477 shares issued and outstanding as of January 26, 2025")
        md = ("| | January 25, 2026 | January 26, 2025 |\n| :--- | :--- | :--- |\n"
              f"| Total assets | 206,803 | 111,601 |\n| {caption} | 24 | 24 |")
        self.assertEqual(_period_end_shares(md, 2026), {2026: 24304.0, 2025: 24477.0})

    def test_02_numbers_after_the_words(self):
        # AMZN FY2021 (before the 2022 split): the caption is split into rows.
        md = ("| | December 31, 2020 | December 31, 2021 |\n| :--- | :--- | :--- |\n"
              "| Total assets | 321,195 | 420,549 |\n| Common stock, $0.01 par value: | | |\n"
              "| Issued shares — 527 and 532 | | |\n| Outstanding shares — 503 and 509 | 5 | 5 |")
        self.assertEqual(_period_end_shares(md, 2021), {2021: 509.0, 2020: 503.0})

    def test_03_a_count_per_column_still_wins_over_the_dates_that_follow_it(self):
        # TSLA FY2025: "3,216 shares ... as of December 31, 2025" must not be read as the 2025 count.
        caption = ("Common stock; $0.001 par value; 6,000 shares authorized; 3,751 and 3,216 shares issued and "
                   "outstanding as of December 31, 2025 and 2024, respectively")
        md = ("| | December 31, 2025 | December 31, 2024 |\n| :--- | :--- | :--- |\n"
              f"| Total assets | 137,806 | 122,070 |\n| {caption} | 3 | 3 |")
        self.assertEqual(_period_end_shares(md, 2025), {2025: 3751.0, 2024: 3216.0})


class TestSecondFilerVocabulary(unittest.TestCase):
    def test_01_aapl_style_labels_and_thousand_share_scale(self):
        result = extract_audit_inputs(build_statement_grids(aapl_payloads()), 2025, [2023, 2024, 2025])
        integrity = assess_statement_integrity(result)
        self.assertTrue(integrity.is_usable, summarize_for_judge(result, integrity))
        fy25 = result.annual[2025]
        self.assertEqual(fy25["revenue"], 416161.0)
        self.assertEqual(fy25["gross_profit"], 195201.0)
        self.assertEqual(fy25["cost_of_revenue"], 220960.0)
        self.assertEqual(fy25["pretax_income"], 132729.0)
        self.assertEqual(fy25["income_tax_expense"], 20719.0)
        self.assertEqual(fy25["net_income"], 112010.0)
        self.assertEqual(fy25["stock_based_compensation"], 12863.0)
        self.assertEqual(fy25["capital_expenditures"], 12715.0)
        self.assertAlmostEqual(fy25["diluted_weighted_shares"], 15004.697, places=3)

        bs = result.to_balance_sheet_input()
        self.assertEqual(bs["marketable_securities"], 96486.0)  # current + non-current
        self.assertEqual(bs["short_term_debt"], 20329.0)        # commercial paper + current term debt
        self.assertEqual(bs["long_term_debt"], 78328.0)
        self.assertEqual(bs["stockholders_equity"], 73733.0)
        self.assertAlmostEqual(bs["period_end_shares_outstanding"], 14773.26, places=2)
        self.assertEqual(integrity.failed_identity_checks, [])

        audit = build_audit_from_inputs(result.to_tool_kwargs())
        self.assertEqual(audit["balance_sheet"]["net_debt"], -33763.0)
        self.assertEqual(audit["balance_sheet"]["share_count_source"], "weighted_average_diluted")


def _balance_fields(rows, year=2031):
    """Balance-sheet fields our extraction reads from a made-up two-year balance sheet (`rows`: label, value, value)."""
    md = "\n".join(["|  | December 31, 2031 | December 31, 2030 |", "| :--- | :--- | :--- |"]
                   + [f"| {label} | {a} | {b} |" for label, a, b in rows])
    payloads = {"balance_sheet": [{"chunk_id": "bs", "fiscal_year": year, "table_markdown": md}]}
    return extract_audit_inputs(build_statement_grids(payloads), year, [year - 1, year]).balance[year]


def _income_fields(rows, year=2031):
    """Annual fields our extraction reads from a made-up two-year income statement (`rows`: label, value, value)."""
    md = "\n".join(["|  | 2031 | 2030 |", "| :--- | :--- | :--- |"]
                   + [f"| {label} | {a} | {b} |" for label, a, b in rows])
    payloads = {"income_statement": [{"chunk_id": "is", "fiscal_year": year, "table_markdown": md}]}
    return extract_audit_inputs(build_statement_grids(payloads), year, [year - 1, year]).annual[year]


class TestTopLinePretaxAndNetIncomeNames(unittest.TestCase):
    """Revenue is the sales / revenue caption (S-X 5-03 caption 1), never a total that adds other income to it."""

    def test_a_profit_vocabulary_filer(self):
        fields = _income_fields([
            ("Sales of Machinery and Energy", "60,000", "58,000"),
            ("Revenues of Financial Products", "4,000", "3,800"),
            ("Total sales and revenues", "64,000", "61,800"),
            ("Selling, general and administrative expenses", "6,000", "5,800"),
            ("Consolidated profit before taxes", "13,000", "12,000"),
            ("Profit of consolidated companies", "10,000", "9,500"),
            ("Equity in profit (loss) of affiliated companies", "300", "250"),
            ("Profit of consolidated and affiliated companies", "10,300", "9,750"),
            ("Less: Profit attributable to noncontrolling interests", "10", "8"),
            ("Profit (attributable to common shareholders)", "10,290", "9,742"),
        ])
        self.assertEqual(fields["revenue"], 64000.0)
        self.assertEqual(fields["pretax_income"], 13000.0)
        self.assertEqual(fields["net_income_total"], 10300.0)
        self.assertEqual(fields["net_income"], 10290.0)

    def test_sales_win_over_a_total_that_adds_other_income(self):
        fields = _income_fields([
            ("Sales and other operating revenues", "196,913", "200,949"),
            ("Income from equity affiliates", "4,000", "5,000"),
            ("Other income", "1,000", "900"),
            ("Total revenues and other income", "201,913", "206,849"),
        ])
        self.assertEqual(fields["revenue"], 196913.0)

    def test_a_bare_total_under_a_revenues_heading(self):
        fields = _income_fields([
            ("Net sales and revenues", "", ""),
            ("Net sales", "38,917", "44,759"),
            ("Finance and interest income", "5,600", "5,800"),
            ("Other income", "1,167", "1,277"),
            ("Total", "45,684", "51,836"),
            ("Costs and expenses", "", ""),
            ("Cost of sales", "28,000", "31,000"),
            ("Total", "38,000", "41,000"),
        ])
        self.assertEqual(fields["revenue"], 45684.0)

    def test_a_total_with_other_income_is_used_when_nothing_else_is_printed(self):
        fields = _income_fields([("Total revenues and other income", "201,913", "206,849")])
        self.assertEqual(fields["revenue"], 201913.0)

    def test_operating_revenues_sales_to_customers_and_consolidated_net_income(self):
        fields = _income_fields([
            ("Net Operating Revenues", "47,941", "47,061"),
            ("Income before income taxes", "15,000", "14,000"),
            ("Consolidated Net Income", "13,137", "10,649"),
            ("Less: Net income attributable to noncontrolling interests", "37", "18"),
            ("Net Income Attributable to Shareowners of The Example Company", "13,100", "10,631"),
        ])
        self.assertEqual(fields["revenue"], 47941.0)
        self.assertEqual(fields["net_income_total"], 13137.0)
        self.assertEqual(fields["net_income"], 13100.0)
        self.assertEqual(_income_fields([("Sales to customers", "94,193", "88,821")])["revenue"], 94193.0)

    def test_pre_tax_earnings_and_net_income_before_allocation(self):
        fields = _income_fields([
            ("Net sales", "86,286", "83,674"),
            ("Pre-tax earnings", "8,747", "9,153"),
            ("Net income before allocation to noncontrolling interests", "7,812", "8,062"),
            ("Consolidated net income attributable to Example", "7,700", "8,000"),
        ])
        self.assertEqual(fields["pretax_income"], 8747.0)
        self.assertEqual(fields["net_income_total"], 7812.0)
        self.assertEqual(fields["net_income"], 7700.0)

    def test_the_noncontrolling_share_is_never_the_company_net_income(self):
        fields = _income_fields([
            ("Revenues", "1,000", "900"),
            ("Net income attributable to noncontrolling interests", "12", "10"),
        ])
        self.assertNotIn("net_income", fields)
        self.assertNotIn("net_income_total", fields)


class TestEquityAndNoncontrollingInterestNames(unittest.TestCase):
    """Parent equity is the owners' line, not the group total; NCI is every noncontrolling line the filer prints."""

    ASSETS = [("Total assets", "300,000", "280,000")]

    def test_a_company_named_parent_line_wins_over_the_group_total(self):
        fields = _balance_fields(self.ASSETS + [
            ("Total liabilities", "190,000", "180,000"),
            ("Redeemable noncontrolling interest", "293", "271"),
            ("Total Example shareholders' equity", "99,617", "91,013"),
            ("Nonredeemable noncontrolling interest", "6,270", "6,408"),
            ("Total shareholders' equity", "105,887", "97,421"),
            ("Total liabilities, redeemable noncontrolling interest, and shareholders' equity", "300,000", "280,000"),
        ])
        self.assertEqual(fields["stockholders_equity"], 99617.0)
        self.assertEqual(fields["noncontrolling_interests"], 6563.0)  # redeemable NCI folded in (293 + 6,270)
        self.assertEqual(fields["redeemable_noncontrolling_interests"], 293.0)

    def test_equity_attributable_to_owners_and_to_noncontrolling_interests(self):
        fields = _balance_fields(self.ASSETS + [
            ("Equity Attributable to Shareowners of The Example Company", "32,169", "24,856"),
            ("Equity attributable to noncontrolling interests", "2,106", "1,516"),
            ("Total Equity", "34,275", "26,372"),
        ])
        self.assertEqual(fields["stockholders_equity"], 32169.0)
        self.assertEqual(fields["noncontrolling_interests"], 2106.0)

    def test_a_company_share_of_equity_and_an_annotated_noncontrolling_line(self):
        fields = _balance_fields(self.ASSETS + [
            ("Example share of equity", "259,386", "263,705"),
            ("Noncontrolling interests (includes redeemable noncontrolling interests of $64 and $87)", "7,240", "7,295"),
            ("Total equity", "266,626", "271,000"),
        ])
        self.assertEqual(fields["stockholders_equity"], 259386.0)
        self.assertEqual(fields["noncontrolling_interests"], 7240.0)

    def test_without_noncontrolling_interests_the_total_is_the_owners_equity(self):
        fields = _balance_fields(self.ASSETS + [
            ("Total liabilities", "200,000", "190,000"),
            ("Total stockholders' equity", "100,000", "90,000"),
            ("Total liabilities and stockholders' equity", "300,000", "280,000"),
        ])
        self.assertEqual(fields["stockholders_equity"], 100000.0)
        self.assertNotIn("noncontrolling_interests", fields)


class TestWorkingCapitalNames(unittest.TestCase):
    """Receivables, payables and inventories under the names filers print."""

    def test_trade_wording_and_a_total_under_inventory_components(self):
        fields = _balance_fields([
            ("Cash and cash equivalents", "1,000", "900"),
            ("Receivables – trade and other", "9,310", "8,856"),
            ("Inventories:", "", ""),
            ("Raw materials", "7,434", "6,681"),
            ("Finished goods", "8,725", "8,329"),
            ("Total inventories", "16,159", "15,010"),
            ("Total current assets", "26,469", "24,766"),
            ("Total assets", "90,000", "85,000"),
            ("Trade payables", "417", "361"),
            ("Total current liabilities", "9,000", "8,000"),
        ])
        self.assertEqual(fields["accounts_receivable"], 9310.0)
        self.assertEqual(fields["inventories"], 16159.0)
        self.assertEqual(fields["accounts_payable"], 417.0)

    def test_trade_accounts_payable_and_merchandise_inventory(self):
        fields = _balance_fields([
            ("Merchandise inventory - net", "17,300", "17,409"),
            ("Total assets", "45,000", "43,000"),
            ("Trade accounts payable", "6,710", "10,742"),
        ])
        self.assertEqual(fields["inventories"], 17300.0)
        self.assertEqual(fields["accounts_payable"], 6710.0)


class TestTaxInterestOperatingAndCurrentTotalNames(unittest.TestCase):
    def test_tax_interest_and_operating_earnings_wording(self):
        fields = _income_fields([
            ("Net sales", "60,000", "58,000"),
            ("Operating earnings", "15,075", "12,000"),
            ("Interest expense, net of portion capitalized", "772", "755"),
            ("Earnings before provision for taxes on income", "14,000", "11,000"),
            ("Provision/(benefit) for taxes on income", "(1,115)", "2,621"),
        ])
        self.assertEqual(fields["operating_income"], 15075.0)
        self.assertEqual(fields["interest_expense"], 772.0)
        self.assertEqual(fields["income_tax_expense"], -1115.0)
        self.assertEqual(_income_fields([("Net sales", "1,000", "900"), ("Tax expense", "120", "110")])["income_tax_expense"],
                         120.0)

    def test_the_tax_sign_is_kept_when_neither_reading_ties_to_net_income(self):
        # Net income holds a large gain from discontinued operations, so neither sign of tax ties out to it.
        fields = _income_fields([
            ("Sales to customers", "85,159", "79,990"),
            ("Earnings before provision for taxes on income", "15,062", "19,359"),
            ("Provision for taxes on income", "1,736", "2,989"),
            ("Net earnings from discontinued operations, net of tax", "21,827", "1,571"),
            ("Net earnings", "35,153", "17,941"),
        ])
        self.assertEqual(fields["income_tax_expense"], 1736.0)

    def test_a_benefit_positive_tax_line_is_turned_when_that_ties_to_net_income(self):
        fields = _income_fields([
            ("Revenues", "1,000", "900"),
            ("Income before income taxes", "200", "180"),
            ("Provision for income taxes", "(50)", "(45)"),
            ("Net income", "150", "135"),
        ])
        self.assertEqual(fields["income_tax_expense"], 50.0)

    def test_net_interest_and_other_taxes_are_never_these_lines(self):
        fields = _income_fields([
            ("Net sales", "1,000", "900"),
            ("Taxes other than income taxes", "40", "38"),
            ("Interest expense, net", "25", "20"),
        ])
        self.assertNotIn("income_tax_expense", fields)
        self.assertNotIn("interest_expense", fields)

    def test_a_bare_current_subtotal_that_carries_values(self):
        fields = _balance_fields([
            ("Cash and cash equivalents", "12,000", "11,000"),
            ("Current receivables", "16,000", "15,000"),
            ("Current assets", "40,596", "38,000"),
            ("Total assets", "130,000", "125,000"),
            ("Accounts payable", "9,000", "8,500"),
            ("Current liabilities", "38,980", "36,000"),
        ])
        self.assertEqual(fields["current_assets"], 40596.0)
        self.assertEqual(fields["current_liabilities"], 38980.0)


def _cash_flow_fields(rows, year=2031):
    """Annual fields our extraction reads from a made-up two-year cash flow statement (`rows`: label, value, value)."""
    md = "\n".join(["|  | 2031 | 2030 |", "| :--- | :--- | :--- |"]
                   + [f"| {label} | {a} | {b} |" for label, a, b in rows])
    payloads = {"cash_flow": [{"chunk_id": "cf", "fiscal_year": year, "table_markdown": md}]}
    return extract_audit_inputs(build_statement_grids(payloads), year, [year - 1, year]).annual[year]


class TestOperatingCashFlowAndCompensationNames(unittest.TestCase):
    def test_net_cash_from_operations_and_stock_compensation_expense(self):
        fields = _cash_flow_fields([
            ("Net income", "88,136", "72,361"),
            ("Depreciation, amortization, and other", "22,287", "13,861"),
            ("Stock compensation expense", "196", "189"),
            ("Net cash from operations", "118,548", "87,582"),
            ("Additions to property and equipment", "(44,477)", "(28,107)"),
        ])
        self.assertEqual(fields["operating_cash_flow"], 118548.0)
        self.assertEqual(fields["stock_based_compensation"], 196.0)
        self.assertEqual(fields["capital_expenditures"], 44477.0)

    def test_a_total_operating_activities_line_bounds_the_operating_section(self):
        fields = _cash_flow_fields([
            ("Net earnings", "14,879", "14,738"),
            ("Share-based payment expense", "247", "232"),
            ("TOTAL OPERATING ACTIVITIES", "19,846", "16,848"),
            ("Capital expenditures", "(3,322)", "(3,062)"),
        ])
        self.assertEqual(fields["operating_cash_flow"], 19846.0)
        self.assertEqual(fields["stock_based_compensation"], 247.0)

    def test_compensation_rows_below_the_operating_total_are_never_the_expense(self):
        fields = _cash_flow_fields([
            ("Net income", "500", "450"),
            ("Net cash from operations", "700", "650"),
            ("Shares withheld for stock-based compensation taxes", "(30)", "(25)"),
        ])
        self.assertNotIn("stock_based_compensation", fields)


class TestDilutedShareNamesAndShareScale(unittest.TestCase):
    def test_diluted_share_rows_as_filers_word_them(self):
        def diluted(rows):
            return _income_fields([("Revenues", "1,000", "900")] + rows).get("diluted_weighted_shares")

        self.assertEqual(diluted([("Diluted net income per share", "$16.70", "$12.36"),
                                  ("Shares used to compute diluted net income per share", "427", "449.7")]), 427.0)
        self.assertEqual(diluted([("Average shares outstanding — basic", "4,303", "4,308"),
                                  ("Average shares outstanding — diluted", "4,313", "4,320")]), 4313.0)
        self.assertEqual(diluted([("Profit per common share — diluted 2", "$18.81", "$22.05"),
                                  ("Weighted-average common shares outstanding (millions)", "", ""),
                                  ("- Basic", "470.0", "486.7"),
                                  ("- Diluted 2", "472.3", "489.4")]), 472.3)

    def test_earnings_per_share_is_never_the_share_count(self):
        self.assertNotIn("diluted_weighted_shares", _income_fields([
            ("Revenues", "1,000", "900"),
            ("Diluted net income per share", "$16.70", "$12.36"),
        ]))

    def test_a_share_count_printed_in_units_is_read_in_millions(self):
        fields = _balance_fields([
            ("Total assets", "130,000", "125,000"),
            ("Common stock (1,048,766,702 and 1,073,692,183 shares outstanding at December 31, 2031 and "
             "December 31, 2030, respectively)", "15", "15"),
        ])
        self.assertAlmostEqual(fields["period_end_shares_outstanding"], 1048.766702, places=4)


def _with_notes(statement_md, notes, year=2031):
    """Extraction over one made-up statement (balance sheet unless it names revenue) plus supporting note tables."""
    kind = "income_statement" if "Revenues" in statement_md else "balance_sheet"
    payloads = {kind: [{"chunk_id": "st", "fiscal_year": year, "table_markdown": statement_md}]}
    note_payloads = [{"chunk_id": f"n{i}", "fiscal_year": year, "table_markdown": md} for i, md in enumerate(notes)]
    return extract_audit_inputs(build_statement_grids(payloads), year, [year - 1, year],
                                supporting_notes=build_note_grids(note_payloads))


INCOME_WITH_DILUTED = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n"
                       "| Weighted-average diluted shares | 1,640 | 1,630 |")
SHARE_ROLL_FORWARD = ("Shares of common stock outstanding were as follows:\n\n### Year Ended\n\n"
                      "|  | December 27, 2031 | December 28, 2030 |\n| :--- | :--- | :--- |\n|  | (In millions) |  |\n"
                      "| Balance, beginning of period | 1,622 | 1,616 |\n| Repurchases of common stock | ( 12 ) | ( 6 ) |\n"
                      "| Balance, end of period | 1,630 | 1,622 |")


class TestPeriodEndSharesFromSupportingNotes(unittest.TestCase):
    def test_a_share_roll_forward_gives_the_period_end_count(self):
        result = _with_notes(INCOME_WITH_DILUTED, [SHARE_ROLL_FORWARD])
        self.assertEqual(result.balance[2031]["period_end_shares_outstanding"], 1630.0)
        self.assertEqual(result.field_provenance["FY2031.period_end_shares_outstanding"]["statement"], "supporting_note")

    def test_a_shares_outstanding_line_in_an_eps_note(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Profit for the period | $8,884 | $10,792 |\n"
                "| Shares outstanding as of December 31, (in millions) | 1,620.0 | 1,640.0 |")
        self.assertEqual(_with_notes(INCOME_WITH_DILUTED, [note]).balance[2031]["period_end_shares_outstanding"], 1620.0)

    def test_a_dollar_roll_forward_far_from_the_share_count_is_refused(self):
        dollars = SHARE_ROLL_FORWARD.replace("| 1,630 | 1,622 |", "| 98,630 | 91,622 |")
        result = _with_notes(INCOME_WITH_DILUTED, [dollars])
        self.assertNotIn("period_end_shares_outstanding", result.balance.get(2031, {}))

    def test_a_table_not_about_shares_is_not_a_share_roll_forward(self):
        reserve = SHARE_ROLL_FORWARD.replace("Shares of common stock outstanding were as follows:",
                                             "Restructuring reserves were as follows:")
        result = _with_notes(INCOME_WITH_DILUTED, [reserve])
        self.assertNotIn("period_end_shares_outstanding", result.balance.get(2031, {}))

    def test_the_balance_sheet_caption_wins_over_a_note(self):
        balance = ("|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n| Total assets | 9,000 | 8,000 |\n"
                   "| Common stock; 1,700 and 1,690 shares issued and outstanding | 2 | 2 |")
        result = _with_notes(balance, [SHARE_ROLL_FORWARD])
        self.assertEqual(result.balance[2031]["period_end_shares_outstanding"], 1700.0)


INCOME_WITHOUT_SHARES = "|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n| Net income | 100 | 90 |"


class TestDilutedSharesFromAnEpsNote(unittest.TestCase):
    def test_the_last_share_count_under_a_diluted_heading(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Basic EPS Calculation |  |  |\n"
                "| Total weighted-average number of common shares outstanding | 1,873 | 1,931 |\n"
                "| Earnings per share of common stock - Basic | $11.41 | $18.36 |\n| Diluted EPS Calculation |  |  |\n"
                "| Weighted-average number of common shares outstanding | 1,873 | 1,931 |\n"
                "| Add: Dilutive effect of employee stock-based awards | 7 | 9 |\n"
                "| Total weighted-average number of common shares outstanding | 1,880 | 1,940 |\n"
                "| Earnings per share of common stock - Diluted | $11.36 | $18.28 |")
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]["diluted_weighted_shares"], 1880.0)

    def test_an_excluded_anti_dilutive_count_is_never_the_diluted_count(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Diluted earnings per common share: |  |  |\n"
                "| Net earnings allocable to common shares, diluted | $6,636 | $6,940 |\n"
                "| Weighted-average common shares outstanding | 559 | 567 |\n"
                "| Dilutive effect of non-participating share-based awards | 1 | 1 |\n"
                "| Weighted-average common shares, as adjusted | 560 | 568 |\n"
                "| Diluted earnings per common share | $11.85 | $12.23 |\n"
                "| Anti-dilutive securities excluded from diluted weighted-average common shares | 0.2 | 0.1 |")
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]["diluted_weighted_shares"], 560.0)

    def test_a_named_diluted_row(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Weighted average shares outstanding | 663.0 | 677.1 |\n"
                "| Total weighted average diluted shares outstanding | 668.2 | 683.1 |\n"
                "| Earnings per share of common stock—assuming dilution | $8.47 | $7.27 |")
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]["diluted_weighted_shares"], 668.2)

    def test_earnings_per_share_named_by_its_heading(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| SHARES IN MILLIONS |  |  |\n"
                "| Basic weighted average common shares outstanding | 2,360.1 | 2,368.2 |\n"
                "| Diluted weighted average common shares outstanding | 2,471.9 | 2,484.0 |\n"
                "| NET EARNINGS PER COMMON SHARE |  |  |\n| Basic | $6.18 | $6.07 |\n| Diluted | $6.02 | $5.90 |")
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]["diluted_weighted_shares"], 2471.9)

    def test_a_table_with_revenue_is_not_an_eps_note(self):
        segment = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n"
                   "| Diluted weighted average shares | 50 | 45 |\n| Diluted earnings per share | $2.00 | $2.00 |")
        self.assertNotIn("diluted_weighted_shares", _with_notes(INCOME_WITHOUT_SHARES, [segment]).annual[2031])

    def test_the_income_statement_count_wins_over_a_note(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                "| Total weighted average diluted shares outstanding | 1,700 | 1,690 |\n| Diluted EPS | $1.00 | $1.00 |")
        self.assertEqual(_with_notes(INCOME_WITH_DILUTED, [note]).annual[2031]["diluted_weighted_shares"], 1640.0)


class TestCompensationAndInterestFromNotes(unittest.TestCase):
    SBC_NOTE = ("### Fiscal Years Ended January 31,\n\n| (Amounts in millions) | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                "| Restricted stock units | $1,258 | $927 |\n| Other | 226 | 207 |\n"
                "| Share-based compensation expense | $2,093 | $1,578 |")
    INTEREST_NOTE = ("The components of other income (expense), net were as follows:\n\n"
                     "| (In thousands) | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                     "| Interest and dividends income | $3,157,000 | $2,994,000 |\n| Interest expense | (2,935,000) | (1,968,000) |\n"
                     "| Other, net | (1,319,000) | (223,000) |")

    def test_compensation_and_interest_the_statements_do_not_print(self):
        annual = _with_notes(INCOME_WITHOUT_SHARES, [self.SBC_NOTE, self.INTEREST_NOTE]).annual[2031]
        self.assertEqual(annual["stock_based_compensation"], 2093.0)
        self.assertEqual(annual["interest_expense"], 2935.0)  # gross cost, positive, in millions

    def test_the_statement_value_wins(self):
        income = INCOME_WITHOUT_SHARES + "\n| Interest expense | 600 | 550 |"
        self.assertEqual(_with_notes(income, [self.INTEREST_NOTE]).annual[2031]["interest_expense"], 600.0)

    def test_a_reconciling_item_is_never_the_total(self):
        reconciliation = ("### Reconciliation of Consolidated profit before taxes:\n\n"
                          "| (Millions of dollars) | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                          "| Total profit from reportable segments | 14,047 | 15,371 |\n"
                          "| Stock-based compensation expense | ( 230 ) | ( 223 ) |")
        self.assertNotIn("stock_based_compensation", _with_notes(INCOME_WITHOUT_SHARES, [reconciliation]).annual[2031])

    def test_net_interest_after_tax_compensation_and_segment_tables_are_refused(self):
        notes = [
            "|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Interest expense, net | 585 | 987 |",
            "|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Compensation expense (after-tax) | 325 | 300 |",
            "|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 500 | 450 |\n| Interest expense | 20 | 18 |",
        ]
        annual = _with_notes(INCOME_WITHOUT_SHARES, notes).annual[2031]
        self.assertNotIn("interest_expense", annual)
        self.assertNotIn("stock_based_compensation", annual)

    def test_a_note_printing_each_year_once_per_block_is_refused(self):
        # One block per plan or segment: the first block is a part of the company, never its total.
        note = ("|  | Domestic |  | Foreign |  |\n|  | 2031 | 2030 | 2031 | 2030 |\n| :--- | :--- | :--- | :--- | :--- |\n"
                "| Interest expense | 40 | 38 | 66 | 60 |\n| Share-based compensation expense | 90 | 85 | 30 | 28 |")
        annual = _with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]
        self.assertNotIn("interest_expense", annual)
        self.assertNotIn("stock_based_compensation", annual)


class TestDebtRowNames(unittest.TestCase):
    def test_notes_and_loans_payable_is_short_term_debt(self):
        fields = _balance_fields([
            ("Total assets", "450,000", "440,000"),
            ("Notes and loans payable", "9,296", "4,955"),
            ("Accounts payable and accrued liabilities", "60,911", "61,000"),
            ("Total current liabilities", "70,207", "65,955"),
            ("Long-term debt", "34,241", "36,755"),
            ("Total liabilities", "180,000", "170,000"),
        ])
        self.assertEqual(fields["short_term_debt"], 9296.0)
        self.assertEqual(fields["long_term_debt"], 34241.0)


class TestTradePayablesSplitOutOfACombinedLine(unittest.TestCase):
    BALANCE = ("|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n| Total assets | 100,000 | 95,000 |\n"
               "| Accounts payable and accrued expenses | 21,715 | 15,485 |\n| Total current liabilities | 30,000 | 25,000 |")

    def test_the_note_that_ties_to_the_combined_line_gives_trade_payables(self):
        note = ("Accounts payable and accrued expenses consisted of the following:\n\n"
                "|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Accounts payable | $5,468 | $5,590 |\n"
                "| Accrued marketing expenses | 5,200 | 4,000 |\n| Other accrued expenses | 11,047 | 5,895 |\n"
                "| Accounts payable and accrued expenses | $21,715 | $15,485 |")
        result = _with_notes(self.BALANCE, [note])
        self.assertEqual(result.balance[2031]["accounts_payable"], 5468.0)
        self.assertEqual(result.field_provenance["FY2031.accounts_payable"]["statement"], "supporting_note")

    def test_a_note_that_does_not_tie_out_is_not_used(self):
        other = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Accounts payable | $900 | $800 |\n"
                 "| Total | $1,500 | $1,300 |")
        result = _with_notes(self.BALANCE, [other])
        self.assertEqual(result.balance[2031]["accounts_payable"], 21715.0)
        self.assertTrue(any("accrued" in w for w in result.warnings))


class TestDepreciationAndAmortizationRows(unittest.TestCase):
    def test_separate_depreciation_and_amortization_rows_add_up(self):
        fields = _cash_flow_fields([
            ("Net income", "4,772", "5,740"),
            ("Depreciation", "546", "493"),
            ("Amortization", "842", "659"),
            ("Amortization of debt issuance costs", "12", "10"),
            ("Net cash provided by operating activities", "6,408", "6,097"),
        ])
        self.assertEqual(fields["depreciation_amortization"], 1388.0)

    def test_a_combined_row_is_taken_as_printed(self):
        fields = _cash_flow_fields([
            ("Net income", "4,772", "5,740"),
            ("Depreciation and amortization", "1,388", "1,152"),
            ("Amortization of intangible assets", "842", "659"),
            ("Net cash provided by operating activities", "6,408", "6,097"),
        ])
        self.assertEqual(fields["depreciation_amortization"], 1388.0)


class TestEquityStatementsWithARowPerDate(unittest.TestCase):
    """Equity statements that print a balance row per date and a column per equity component."""

    EQUITY = ("Consolidated Statements of Shareholders' Deficit\n\n"
              "|  |  | Common Stock | Capital in Excess of Par Value | Retained Earnings | Total |\n"
              "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
              "|  | Shares | Amount |  |  |  |\n"
              "| Balance January 31, 2030 | 568 | $284 | $— | $( 14,862 ) | $( 14,578 ) |\n"
              "| Share-based payment expense | — | — | 232 | — | 232 |\n"
              "| Repurchases of common stock | ( 7 ) | ( 4 ) | ( 100 ) | ( 1,500 ) | ( 1,604 ) |\n"
              "| Balance January 30, 2031 | 561 | $280 | $132 | $( 16,362 ) | $( 15,950 ) |")

    def test_the_period_end_balance_row_in_the_shares_column(self):
        income = INCOME_WITH_DILUTED.replace("| 1,640 | 1,630 |", "| 560 | 568 |")
        result = _with_notes(income, [self.EQUITY])
        self.assertEqual(result.balance[2031]["period_end_shares_outstanding"], 561.0)

    def test_an_outstanding_column_in_a_share_activity_table(self):
        activity = ("| Common Stock Share Activity (millions of shares) | Issued | Held in Treasury | Outstanding |\n"
                    "| :--- | :--- | :--- | :--- |\n| Balance as of December 31, 2030 | 8,019 | ( 3,666 ) | 4,353 |\n"
                    "| Share repurchases, at cost | — | ( 182 ) | ( 182 ) |\n"
                    "| Balance as of December 31, 2031 | 8,019 | ( 3,840 ) | 4,179 |")
        income = INCOME_WITH_DILUTED.replace("| 1,640 | 1,630 |", "| 4,200 | 4,300 |")
        self.assertEqual(_with_notes(income, [activity]).balance[2031]["period_end_shares_outstanding"], 4179.0)

    def test_a_preferred_shares_column_is_never_the_common_count(self):
        equity = ("|  |  | Preferred and Common Stock |  |  |\n| :--- | :--- | :--- | :--- | :--- |\n"
                  "| (in millions) | Preferred Stock Shares | Common Stock Shares | Amount | Total |\n"
                  "| Balances as of May 31, 2030 | 9 | 2,846 | $34,000 | $20,000 |\n"
                  "| Balances as of May 31, 2031 | 8 | 2,880 | $38,000 | $43,000 |")
        income = INCOME_WITH_DILUTED.replace("| 1,640 | 1,630 |", "| 2,900 | 2,880 |")
        self.assertEqual(_with_notes(income, [equity]).balance[2031]["period_end_shares_outstanding"], 2880.0)

    def test_a_share_of_equity_column_is_dollars_not_a_share_count(self):
        equity = ("|  | Common Stock | Company Share of Equity | Total Equity |\n| :--- | :--- | :--- | :--- |\n"
                  "| Balance as of December 31, 2030 | 15,752 | 263,705 | 270,000 |\n"
                  "| Balance as of December 31, 2031 | 16,000 | 259,386 | 266,626 |")
        self.assertNotIn("period_end_shares_outstanding", _with_notes(INCOME_WITHOUT_SHARES, [equity]).balance.get(2031, {}))

    def test_a_paid_in_capital_credit_is_not_the_compensation_expense(self):
        equity = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Beginning balance | 24,266 | 26,962 |\n"
                  "| Stock-based compensation | 371 | 380 |\n| Ending balance | 24,637 | 27,342 |")
        self.assertNotIn("stock_based_compensation", _with_notes(INCOME_WITHOUT_SHARES, [equity]).annual[2031])

    def test_a_flow_row_inside_the_year_block_in_the_total_column(self):
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [self.EQUITY]).annual[2031]["stock_based_compensation"], 232.0)


class TestDilutedColumnUnderEachYear(unittest.TestCase):
    def test_the_diluted_column_of_an_eps_note(self):
        note = ("|  | 2031 |  | 2030 |  |\n| :--- | :--- | :--- | :--- | :--- |\n"
                "| (shares in millions, per-share amounts in dollars) | Diluted | Basic | Diluted | Basic |\n"
                "| Net income attributable to common shareholders | 8,701 | 8,704 | 6,556 | 6,556 |\n"
                "| Shares of common stock outstanding | 1,061 | 1,061 | 1,085 | 1,085 |\n"
                "| Employee compensation-related shares | 8 | — | 10 | — |\n"
                "| Total average equivalent shares | 1,068 | 1,061 | 1,094 | 1,085 |\n"
                "| Net EPS | 8.14 | 8.20 | 5.99 | 6.04 |")
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]["diluted_weighted_shares"], 1068.0)


class TestBareTotalIsTheTopLineOnlyUnderTheSalesCaption(unittest.TestCase):
    """A bare "Total" replaces revenue only under the sales / revenues caption, never under a cost heading."""

    def test_a_total_under_a_cost_heading_never_replaces_revenue(self):
        for heading in ("Cost of sales", "Costs of revenues", "Cost of sales and expenses", "Operating expenses"):
            with self.subTest(heading=heading):
                fields = _income_fields([
                    ("Net revenues", "1,000", "900"),
                    (heading, "", ""),
                    ("Product", "300", "280"),
                    ("Service", "100", "90"),
                    ("Total", "400", "370"),
                ])
                self.assertEqual(fields["revenue"], 1000.0)

    def test_a_total_smaller_than_the_sales_line_is_a_breakdown(self):
        fields = _income_fields([
            ("Net sales", "1,000", "900"),
            ("Revenues", "", ""),
            ("Licensing", "30", "25"),
            ("Royalties", "20", "15"),
            ("Total", "50", "40"),
        ])
        self.assertEqual(fields["revenue"], 1000.0)

    def test_a_total_below_a_cost_line_is_not_the_top_line(self):
        fields = _income_fields([
            ("Net sales", "1,000", "900"),
            ("Cost of sales", "600", "540"),
            ("Revenues", "", ""),
            ("Product", "700", "650"),
            ("Service", "500", "450"),
            ("Total", "1,200", "1,100"),
        ])
        self.assertEqual(fields["revenue"], 1000.0)

    def test_a_total_under_a_revenues_heading_without_a_sales_line(self):
        fields = _income_fields([
            ("Revenues", "", ""),
            ("Products", "700", "650"),
            ("Services", "300", "280"),
            ("Total", "1,000", "930"),
            ("Costs and expenses", "", ""),
            ("Cost of products", "400", "380"),
            ("Total", "800", "760"),
        ])
        self.assertEqual(fields["revenue"], 1000.0)


class TestNetIncomeAttributableToTheCompany(unittest.TestCase):
    """The owners' net income is the group total less the noncontrolling share, never a line allocated to other
    security holders."""

    def test_lines_allocated_to_other_security_holders_are_never_the_net_income(self):
        for label in ("Earnings attributable to participating securities",
                      "Net income attributable to preferred stockholders",
                      "Net income attributable to unvested restricted stock",
                      "Income attributable to discontinued operations"):
            with self.subTest(label=label):
                fields = _income_fields([("Revenues", "1,000", "900"), ("Net income", "100", "90"), (label, "2", "2")])
                self.assertEqual(fields["net_income"], 100.0)
                self.assertNotIn("net_income_attributable", fields)

    def test_an_attributable_line_far_below_the_total_is_refused(self):
        fields = _income_fields([
            ("Revenues", "1,000", "900"),
            ("Net income", "100", "90"),
            ("Income attributable to exchangeable unitholders", "3", "3"),
        ])
        self.assertEqual(fields["net_income"], 100.0)

    def test_a_large_noncontrolling_share_that_ties_out_is_kept(self):
        fields = _income_fields([
            ("Revenues", "10,000", "9,000"),
            ("Net income", "1,000", "900"),
            ("Less: net income attributable to noncontrolling interests", "600", "500"),
            ("Net income attributable to common stockholders", "400", "400"),
        ])
        self.assertEqual(fields["net_income"], 400.0)
        self.assertEqual(fields["net_income_total"], 1000.0)


def _statements(income_md, balance_md, year=2031):
    payloads = {
        "income_statement": [{"chunk_id": "is", "fiscal_year": year, "table_markdown": income_md}],
        "balance_sheet": [{"chunk_id": "bs", "fiscal_year": year, "table_markdown": balance_md}],
    }
    return extract_audit_inputs(build_statement_grids(payloads), year, [year - 1, year])


BALANCE_WITH_235_SHARES = ("|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n"
                           "| Total assets | 9,000 | 8,000 |\n"
                           "| Common stock; 235 and 230 shares issued and outstanding | 2 | 2 |")


class TestEarningsPerShareIsNeverTheDilutedCount(unittest.TestCase):
    def test_per_share_amounts_are_never_the_share_count(self):
        for label, cells in (("Earnings per share - fully diluted", ("$4.30", "$3.90")),
                             ("Earnings per share - fully diluted", ("4.30", "3.90")),
                             ("Diluted net income per share – Class A shares", ("4.30", "3.90"))):
            with self.subTest(label=label, cells=cells):
                fields = _income_fields([("Revenues", "1,000", "900"), (label, *cells)])
                self.assertNotIn("diluted_weighted_shares", fields)

    def test_a_fully_diluted_share_count(self):
        fields = _income_fields([("Revenues", "1,000", "900"), ("Fully diluted shares outstanding", "23.5", "23.0")])
        self.assertEqual(fields["diluted_weighted_shares"], 23.5)

    def test_an_eps_note_skips_a_per_share_row_for_the_count(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Net income | $100 | $90 |\n"
                "| Earnings per share - fully diluted | $4.30 | $3.90 |\n"
                "| Weighted average shares outstanding - diluted | 23.5 | 23.0 |")
        self.assertEqual(_with_notes(INCOME_WITHOUT_SHARES, [note]).annual[2031]["diluted_weighted_shares"], 23.5)

    def test_a_diluted_count_far_from_the_period_end_count_is_dropped(self):
        income = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n"
                  "| Weighted-average diluted shares | 4.3 | 3.9 |")
        result = _statements(income, BALANCE_WITH_235_SHARES)
        self.assertNotIn("diluted_weighted_shares", result.annual[2031])
        self.assertNotIn("weighted_diluted_shares", result.balance[2031])
        self.assertEqual(result.balance[2031]["period_end_shares_outstanding"], 235.0)
        self.assertTrue(any("diluted" in w for w in result.warnings))

    def test_a_diluted_count_near_the_period_end_count_is_kept(self):
        income = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n"
                  "| Weighted-average diluted shares | 240 | 236 |")
        result = _statements(income, BALANCE_WITH_235_SHARES)
        self.assertEqual(result.balance[2031]["weighted_diluted_shares"], 240.0)


DILUTED_1481 = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n"
                "| Weighted-average diluted shares | 1,481 | 1,488 |")


class TestShareClassesAddUpToThePeriodEndCount(unittest.TestCase):
    def test_one_caption_per_class_is_summed(self):
        balance = ("|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n"
                   "| Total assets | 9,000 | 8,000 |\n"
                   "| Redeemable preferred stock; 1 and 1 shares outstanding | — | — |\n"
                   "| Class A convertible — 281 and 290 shares outstanding | — | — |\n"
                   "| Class B — 1,202 and 1,186 shares outstanding | 3 | 3 |")
        result = _statements(DILUTED_1481, balance)
        self.assertEqual(result.balance[2031]["period_end_shares_outstanding"], 1483.0)
        self.assertEqual(result.balance[2031]["weighted_diluted_shares"], 1481.0)

    def test_a_count_of_some_classes_only_never_drops_the_diluted_count(self):
        balance = ("|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n"
                   "| Total assets | 9,000 | 8,000 |\n"
                   "| Class A common stock; 281 and 290 shares outstanding | — | — |")
        result = _statements(DILUTED_1481, balance)
        self.assertEqual(result.balance[2031]["weighted_diluted_shares"], 1481.0)
        self.assertNotIn("period_end_shares_outstanding", result.balance[2031])
        self.assertTrue(any("period-end" in w for w in result.warnings))


class TestPeriodEndSharesFromNotesNeedADilutedReference(unittest.TestCase):
    RSU_ACTIVITY = ("| Restricted stock units | Shares (in thousands) | Weighted-average grant date fair value |\n"
                    "| :--- | :--- | :--- |\n| Balance at December 31, 2030 | 4,800 | $50.00 |\n"
                    "| Granted | 1,200 | $60.00 |\n| Balance at December 31, 2031 | 5,000 | $55.00 |")

    def test_without_a_diluted_count_no_note_count_is_taken(self):
        for note in (self.RSU_ACTIVITY, SHARE_ROLL_FORWARD):
            with self.subTest(note=note[:30]):
                result = _with_notes(INCOME_WITHOUT_SHARES, [note])
                self.assertNotIn("period_end_shares_outstanding", result.balance.get(2031, {}))

    def test_without_a_diluted_count_a_row_where_issued_less_treasury_is_outstanding_is_taken(self):
        activity = ("| Common Stock Share Activity (millions of shares) | Issued | Held in Treasury | Outstanding |\n"
                    "| :--- | :--- | :--- | :--- |\n| Balance as of December 31, 2030 | 8,000 | ( 3,700 ) | 4,300 |\n"
                    "| Share repurchases | — | ( 180 ) | ( 180 ) |\n| Balance as of December 31, 2031 | 8,000 | ( 3,880 ) | 4,120 |")
        result = _with_notes(INCOME_WITHOUT_SHARES, [activity])
        self.assertEqual(result.balance[2031]["period_end_shares_outstanding"], 4120.0)
        untied = activity.replace("| 4,120 |", "| 4,500 |")
        self.assertNotIn("period_end_shares_outstanding", _with_notes(INCOME_WITHOUT_SHARES, [untied]).balance.get(2031, {}))

    def test_a_count_stated_in_thousands_is_read_in_millions(self):
        equity = ("Consolidated Statements of Stockholders' Equity (shares in thousands)\n\n"
                  "|  | Shares | Amount | Total |\n| :--- | :--- | :--- | :--- |\n"
                  "| Balance December 31, 2030 | 51,600 | $52 | $9,000 |\n"
                  "| Balance December 31, 2031 | 52,000 | $52 | $9,400 |")
        income = INCOME_WITH_DILUTED.replace("| 1,640 | 1,630 |", "| 52.4 | 51.9 |")
        self.assertEqual(_with_notes(income, [equity]).balance[2031]["period_end_shares_outstanding"], 52.0)

    def test_an_income_statement_count_stated_in_thousands_is_read_in_millions(self):
        income = ("(In thousands, except per share data)\n\n|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                  "| Revenues | 1,000 | 900 |\n| Weighted-average diluted shares | 52,400 | 51,900 |")
        self.assertEqual(_with_notes(income, []).annual[2031]["diluted_weighted_shares"], 52.4)


INCOME_WITH_810_DILUTED = INCOME_WITH_DILUTED.replace("| 1,640 | 1,630 |", "| 810 | 815 |")


class TestEquityStatementShareBlocks(unittest.TestCase):
    """With treasury stock, the common stock share column is the issued count: outstanding is issued less treasury."""

    def test_two_share_columns_under_block_headers_the_grid_does_not_keep_are_refused(self):
        # "Common Stock" and "Treasury Stock" each span "Shares | Amount": the lowest heads alone cannot tell the
        # issued count from the treasury count (or two share classes), so no count is taken.
        equity = ("|  | Common Stock |  | Treasury Stock |  |  |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n"
                  "|  | Shares | Amount | Shares | Amount | Total |\n"
                  "| Balance December 31, 2030 | 1,000 | $10 | ( 180 ) | $( 9,000 ) | $5,000 |\n"
                  "| Balance December 31, 2031 | 1,000 | $10 | ( 200 ) | $( 10,000 ) | $4,600 |")
        result = _with_notes(INCOME_WITH_810_DILUTED, [equity])
        self.assertNotIn("period_end_shares_outstanding", result.balance.get(2031, {}))
        self.assertTrue(any("share-count columns" in w for w in result.warnings))

    def test_common_and_treasury_share_columns_give_issued_less_treasury(self):
        equity = ("|  | Common Stock Shares | Amount | Treasury Stock Shares | Treasury Stock Amount | Total |\n"
                  "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
                  "| Balance December 31, 2030 | 1,000 | $10 | ( 180 ) | $( 9,000 ) | $5,000 |\n"
                  "| Balance December 31, 2031 | 1,000 | $10 | ( 200 ) | $( 10,000 ) | $4,600 |")
        self.assertEqual(_with_notes(INCOME_WITH_810_DILUTED, [equity]).balance[2031]["period_end_shares_outstanding"],
                         800.0)

    def test_an_issued_count_next_to_treasury_stock_without_its_share_count_is_refused(self):
        equity = ("|  | Common Shares | Common Stock Amount | Treasury Stock, at cost | Total |\n"
                  "| :--- | :--- | :--- | :--- | :--- |\n"
                  "| Balance December 31, 2030 | 1,000 | $10 | $( 9,000 ) | $5,000 |\n"
                  "| Balance December 31, 2031 | 1,000 | $10 | $( 10,000 ) | $4,600 |")
        result = _with_notes(INCOME_WITH_810_DILUTED, [equity])
        self.assertNotIn("period_end_shares_outstanding", result.balance.get(2031, {}))
        # Without treasury stock held at that date, the issued count is the outstanding count.
        no_treasury = equity.replace("$( 10,000 )", "—").replace("| 1,000 | $10 | — |", "| 820 | $10 | — |")
        self.assertEqual(_with_notes(INCOME_WITH_810_DILUTED, [no_treasury]).balance[2031]["period_end_shares_outstanding"],
                         820.0)


def _filing_with_notes(statement_mds, notes, year=2031):
    """Extraction over made-up statements ({kind: markdown}) of one filing plus its supporting note tables."""
    payloads = {kind: [{"chunk_id": kind, "fiscal_year": year, "table_markdown": md}] for kind, md in statement_mds.items()}
    note_payloads = [{"chunk_id": f"n{i}", "fiscal_year": year, "table_markdown": md} for i, md in enumerate(notes)]
    return extract_audit_inputs(build_statement_grids(payloads), year, [year - 1, year],
                                supporting_notes=build_note_grids(note_payloads))


class TestCompensationAndInterestFromNotesTieToTheFiling(unittest.TestCase):
    """A note's unit and size must agree with the filing's own statements."""

    INCOME_IN_THOUSANDS = ("(In thousands)\n\n|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                           "| Revenues | 1,000,000 | 900,000 |\n| Operating income | 100,000 | 90,000 |")
    INCOME_IN_MILLIONS = ("(In millions)\n\n|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                          "| Revenues | 1,000 | 900 |\n| Operating income | 100 | 90 |")
    BALANCE_IN_MILLIONS = ("(In millions)\n\n|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n"
                           "| Cash and cash equivalents | 500 | 400 |\n| Total assets | 9,000 | 8,000 |")

    def test_a_note_without_a_unit_takes_the_unit_of_the_statements(self):
        note = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Stock-based compensation expense | 10,000 | 9,000 |\n"
                "| Interest expense | 5,000 | 4,000 |")
        annual = _filing_with_notes({"income_statement": self.INCOME_IN_THOUSANDS}, [note]).annual[2031]
        self.assertEqual(annual["stock_based_compensation"], 10.0)
        self.assertEqual(annual["interest_expense"], 5.0)

    def test_a_note_stating_its_own_unit_keeps_it(self):
        note = ("| (In millions) | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Stock-based compensation expense | 12 | 11 |")
        annual = _filing_with_notes({"income_statement": self.INCOME_IN_THOUSANDS}, [note]).annual[2031]
        self.assertEqual(annual["stock_based_compensation"], 12.0)

    def test_compensation_above_the_years_costs_and_expenses_is_refused(self):
        note = ("| (In millions) | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Stock-based compensation expense | 10,000 | 9,000 |")
        result = _filing_with_notes({"income_statement": self.INCOME_IN_MILLIONS}, [note])
        self.assertNotIn("stock_based_compensation", result.annual[2031])
        self.assertTrue(any("stock_based_compensation" in w for w in result.warnings))

    def test_a_loss_making_company_paying_half_its_revenue_in_stock_keeps_it(self):
        income = self.INCOME_IN_MILLIONS.replace("| Operating income | 100 | 90 |", "| Operating loss | ( 1,000 ) | ( 900 ) |")
        note = ("| (In millions) | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Stock-based compensation expense | 900 | 800 |")
        self.assertEqual(_filing_with_notes({"income_statement": income}, [note]).annual[2031]["stock_based_compensation"],
                         900.0)

    def test_interest_above_half_of_total_assets_is_refused_and_a_levered_company_keeps_its_own(self):
        statements = {"income_statement": self.INCOME_IN_MILLIONS, "balance_sheet": self.BALANCE_IN_MILLIONS}
        for interest, kept in (("50,000", False), ("1,500", True)):
            with self.subTest(interest=interest):
                note = f"| (In millions) | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Interest expense | {interest} | 900 |"
                result = _filing_with_notes(statements, [note])
                self.assertEqual("interest_expense" in result.annual[2031], kept)
                self.assertEqual(any("interest_expense" in w for w in result.warnings), not kept)


class TestShareCountUnits(unittest.TestCase):
    """A share count's unit: the one stated for shares, else the statement's scale, else its size; never more shares
    than any company has."""

    def test_single_shares_below_a_hundred_million_in_a_caption(self):
        caption = "Common stock; 45,123,456 and 44,000,000 shares issued and outstanding"
        for unit in ("(In thousands, except share data)\n\n", ""):
            with self.subTest(unit=unit):
                md = (f"{unit}|  | December 31, 2031 | December 31, 2030 |\n| :--- | :--- | :--- |\n"
                      f"| Total assets | 9,000 | 8,000 |\n| {caption} | 45 | 44 |")
                self.assertAlmostEqual(_period_end_shares(md, 2031)[2031], 45.123456, places=6)

    def test_single_shares_in_a_table_that_excepts_share_counts_from_its_thousands(self):
        income = ("(In thousands, except share and per share data)\n\n|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                  "| Revenues | 1,000 | 900 |\n| Weighted-average diluted shares | 12,345,678 | 12,000,000 |")
        self.assertAlmostEqual(_with_notes(income, []).annual[2031]["diluted_weighted_shares"], 12.345678, places=6)

    def test_the_unit_that_makes_diluted_and_period_end_agree(self):
        # The income statement states no unit for its 25,400 (thousands, by the balance sheet's count of single shares).
        income = ("|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n| Revenues | 1,000 | 900 |\n"
                  "| Weighted-average diluted shares | 25,400 | 25,100 |")
        balance = ("(In thousands, except share data)\n\n|  | December 31, 2031 | December 31, 2030 |\n"
                   "| :--- | :--- | :--- |\n| Total assets | 9,000 | 8,000 |\n"
                   "| Common stock; 25,123,456 and 24,900,000 shares issued and outstanding | 25 | 25 |")
        result = _statements(income, balance)
        self.assertAlmostEqual(result.balance[2031]["period_end_shares_outstanding"], 25.123456, places=6)
        self.assertAlmostEqual(result.balance[2031]["weighted_diluted_shares"], 25.4, places=6)
        # A count whose unit its statement states is never read in another one: the far diluted count is dropped.
        stated = _statements("(In millions, except per share data)\n\n" + income, balance)
        self.assertNotIn("weighted_diluted_shares", stated.balance[2031])
        self.assertAlmostEqual(stated.balance[2031]["period_end_shares_outstanding"], 25.123456, places=6)

    def test_millions_stated_for_the_statement_hold_for_a_large_count(self):
        income = ("(In millions, except per share data)\n\n|  | 2031 | 2030 |\n| :--- | :--- | :--- |\n"
                  "| Revenues | 1,000 | 900 |\n| Weighted-average diluted shares | 24,800 | 24,900 |")
        self.assertEqual(_with_notes(income, []).annual[2031]["diluted_weighted_shares"], 24800.0)


class TestTaxSignWhenNeitherReadingTies(unittest.TestCase):
    """Equity income below the tax line: neither sign of tax ties to net income, so the statement's own sign
    convention decides."""

    def test_a_tax_printed_negative_on_a_statement_printing_costs_negative_is_an_expense(self):
        fields = _income_fields([
            ("Revenues", "2,000", "1,800"),
            ("Cost of sales", "( 600 )", "( 550 )"),
            ("Operating expenses", "( 400 )", "( 380 )"),
            ("Income before income taxes", "1,000", "870"),
            ("Provision for income taxes", "( 210 )", "( 180 )"),
            ("Equity in earnings of affiliates, net of tax", "100", "90"),
            ("Net income", "890", "780"),
        ])
        self.assertEqual(fields["income_tax_expense"], 210.0)

    def test_a_tax_benefit_on_a_statement_printing_costs_positive_stays_a_benefit(self):
        fields = _income_fields([
            ("Revenues", "2,000", "1,800"),
            ("Cost of sales", "600", "550"),
            ("Operating expenses", "400", "380"),
            ("Income before income taxes", "1,000", "870"),
            ("Income tax expense (benefit)", "( 50 )", "( 40 )"),
            ("Equity in earnings of affiliates, net of tax", "100", "90"),
            ("Net income", "1,150", "1,000"),
        ])
        self.assertEqual(fields["income_tax_expense"], -50.0)

    def test_interest_printed_as_a_deduction_below_operating_income_does_not_hide_the_convention(self):
        # Operating costs printed positive; interest expense printed as a deduction below operating income.
        fields = _income_fields([
            ("Revenues", "2,000", "1,800"),
            ("Cost of sales", "600", "550"),
            ("Operating expenses", "400", "380"),
            ("Operating income", "1,000", "870"),
            ("Interest expense", "( 40 )", "( 35 )"),
            ("Income before income taxes and equity income", "960", "835"),
            ("Income tax provision (benefit)", "( 50 )", "( 40 )"),
            ("Equity income in affiliates", "100", "90"),
            ("Net income", "1,110", "965"),
        ])
        self.assertEqual(fields["income_tax_expense"], -50.0)

    def test_a_negative_tax_without_a_sign_convention_is_left_missing(self):
        rows = [
            ("Revenues", "2,000", "1,800"),
            ("Income before income taxes", "1,000", "870"),
            ("Provision for income taxes", "( 210 )", "( 180 )"),
            ("Equity in earnings of affiliates, net of tax", "100", "90"),
            ("Net income", "890", "780"),
        ]
        md = "\n".join(["|  | 2031 | 2030 |", "| :--- | :--- | :--- |"] + [f"| {l} | {a} | {b} |" for l, a, b in rows])
        result = _with_notes(md, [])
        self.assertNotIn("income_tax_expense", result.annual[2031])
        self.assertTrue(any("income tax" in w for w in result.warnings))


class TestLabelAnnotations(unittest.TestCase):
    """A note reference or an allowance clause on a line item does not hide it."""

    def test_note_references_and_allowance_clauses(self):
        fields = _balance_fields([
            ("Cash and cash equivalents (Notes 1 and 2)", "1,250", "980"),
            ("Marketable securities (Notes 1 and 2)", "400", "300"),
            ("Trade receivables, net of allowances for doubtful accounts of $16 and of $23 , respectively", "2,224", "2,100"),
            ("Total current assets", "3,874", "3,380"),
            ("Total assets", "9,000", "8,000"),
        ])
        self.assertEqual(fields["cash_and_equivalents"], 1250.0)
        self.assertEqual(fields["marketable_securities"], 400.0)
        self.assertEqual(fields["accounts_receivable"], 2224.0)


if __name__ == "__main__":
    unittest.main()
