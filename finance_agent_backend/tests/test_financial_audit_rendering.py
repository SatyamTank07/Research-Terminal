"""Rendering tests for the upgraded financial audit presentation layer.

Validates:
1. The Lead Synthesizer's financial audit context renders the VERIFIED TABLES from a deterministic
   TSLA audit (correct liquid cash, net cash, share count source, severity-ranked findings).
2. The financial_audit_only synthesis mandate and instruction carry the 9-section structure.
3. The ingestion parser emits a compact statement table instead of `Col_n` columns for split-cell HTML.
"""

import unittest

from bs4 import BeautifulSoup

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor.agent_financial_auditor import build_audit_from_inputs
from app.agents.specialized.financial_auditor.context import build_statement_grids, extract_audit_inputs
from app.agents.specialized.financial_auditor.context.audit_inputs import UncountedSecurities
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from app.agents.specialized.financial_auditor.modules.statement_integrity import assess_statement_integrity
from app.agents.specialized.financial_auditor.state_financial_auditor import FinancialAuditOutput
from app.agents.specialized.lead_synthesizer.report_citations import NullCiter
from app.services.ingestion.sec_parser import SECParser
from tests.statement_fixtures import tsla_payloads


def _tsla_audit_output() -> FinancialAuditOutput:
    extraction = extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025])
    integrity = assess_statement_integrity(extraction)
    data = build_audit_from_inputs(extraction.to_tool_kwargs())
    data.update({
        "ticker": "TSLA",
        "fiscal_year": 2025,
        "auditor_summary": "**Earnings Quality** Operating income $4,355M.",
        "restatement_notes": ["Single filing available; cross-filing restatement review not possible."],
        "data_quality": {
            "extraction_mode": "deterministic",
            "completeness_score": integrity.completeness_score,
            "identity_checks": integrity.identity_checks,
        },
        "income_statement_markdown_table": extraction.clean_tables["income_statement"],
    })
    return FinancialAuditOutput.model_validate(data)


class TestFinancialAuditRendering(unittest.TestCase):

    def test_a_one_off_prints_its_place_in_words_and_the_basis_before_the_rationale(self):
        def line(**item):
            audit = _tsla_audit_output()
            audit.earnings_quality[-1].adjustments = [NormalizationAdjustment(
                fiscal_year=2025, label="Loss on debt redemption", amount=356.0, direction="depressed_reported_earnings",
                rationale="Affects operating income.", **item)]
            prompt = render_prompt("lead_synthesizer", "financial_audit_context.j2", financial_audit=audit)
            return next(text for text in prompt.splitlines() if text.startswith("- Normalization FY2025:"))

        self.assertIn("affects pre-tax income, below operating income) — From the filing's totals.",
                      line(affects="below_operating_income", basis="From the filing's totals."))
        self.assertIn("affects pre-tax income, place in the income statement not confirmed)", line(affects="place_unknown"))
        self.assertIn("affects operating income) — Affects operating income.", line(affects="operating_income"))

    def test_00_identity_checks_line_says_what_was_tested(self):
        def line(checks):
            audit = _tsla_audit_output()
            audit.data_quality.identity_checks = checks
            prompt = render_prompt("lead_synthesizer", "financial_audit_context.j2", financial_audit=audit)
            return next(text for text in prompt.splitlines() if text.startswith("- Data Quality:"))

        def check(covers, status="passed", **extra):
            return {"name": f"FY2025 {covers}: a = b", "covers": covers, "status": status, **extra}

        passed = [check("balance sheet"), check("balance sheet"), check("cash flow")]
        self.assertIn("3/3 accounting identity checks passed (balance sheet, cash flow)", line(passed))
        failed = check("cash flow", "failed", removed_fields=["operating_cash_flow"])
        self.assertIn("1/2 accounting identity checks passed (balance sheet, cash flow); failed: FY2025 cash flow: "
                      "a = b (tagged value not used: operating cash flow)", line([passed[0], failed]))
        none = line([])
        self.assertIn("no accounting identity check could be run", none)
        self.assertNotIn("0/0", none)

    def test_01_synthesizer_context_tables(self):
        prompt = render_prompt(
            "lead_synthesizer", "prompt_lead_synthesizer.j2",
            ticker="TSLA",
            company_name="Tesla, Inc.",
            fiscal_year=2025,
            financial_audit=_tsla_audit_output(),
            query_type="financial_audit_only",
            user_query="Audit Tesla's financial statements",
        )
        for marker in [
            "VERIFIED TABLE A", "VERIFIED TABLE B", "VERIFIED TABLE C", "VERIFIED TABLE D",
            "VERIFIED TABLE E", "VERIFIED TABLE F",
            "| Metric | FY2023 | FY2024 | FY2025 |",
            "| Revenue | 96,773.0 | 97,690.0 | 94,827.0 |",
            "| Total liquid cash | $44,059.0M |",
            "| Net debt (negative = net cash) | $-35,683.0M |",
            "| Valuation share count | 3,751.0M (period_end_basic_exceeds_weighted_diluted) |",
            "| HIGH | TAX_ANOMALY | 2023 |",
            "Completeness: 100%",
            "accounting identity checks passed",
            "`earnings_quality_commentary`",
            "| Total revenues | 94,827 | 97,690 | 96,773 |",
        ]:
            self.assertIn(marker, prompt)
        # Table rows must be on separate lines (macro newline handling).
        self.assertIn("| Revenue | 96,773.0 | 97,690.0 | 94,827.0 |\n| Revenue growth % |", prompt)
        self.assertNotIn("forensic_red_flags", prompt)

    def test_02_financial_audit_instruction_and_report_layout(self):
        instruction = render_prompt(
            "lead_synthesizer", "write.j2",
            ticker="TSLA",
            company_name="Tesla, Inc.",
            fiscal_year=2025,
            query_type="financial_audit_only",
        )
        self.assertIn("route `financial_audit_only`", instruction)

        report = render_prompt(
            "lead_synthesizer", "report/financial_audit_only.j2",
            ticker="TSLA", company_name="Tesla, Inc.", fiscal_year=2025, query_type="financial_audit_only",
            financial_audit=_tsla_audit_output(), p={}, notes=[], provenance="template_default", removed_sentences=0,
            cite=NullCiter(),
        )
        self.assertIn("# Financial Statement Audit & Quality of Earnings: Tesla, Inc. (TSLA)", report)
        self.assertIn("| Revenue | 96,773.0 | 97,690.0 | 94,827.0 |\n| Revenue growth % |", report)
        self.assertIn("| Total revenues | 94,827 | 97,690 | 96,773 |", report)

    def test_02b_an_unread_balance_sheet_line_prints_n_a_and_never_zero(self):
        audit = _tsla_audit_output()
        audit.balance_sheet = audit.balance_sheet.model_copy(update={
            "cash_and_equivalents": None, "marketable_securities": None, "total_liquid_cash": None, "net_debt": None,
            "stockholders_equity": None, "valuation_shares_outstanding": None, "share_count_source": "unknown"})
        report = render_prompt(
            "lead_synthesizer", "report/financial_audit_only.j2",
            ticker="TSLA", company_name="Tesla, Inc.", fiscal_year=2025, query_type="financial_audit_only",
            financial_audit=audit, p={}, notes=[], provenance="template_default", removed_sentences=0, cite=NullCiter(),
        )
        for label in ("Cash & equivalents", "Marketable securities", "Total liquid cash", "Net debt (negative = net cash)",
                      "Stockholders' equity", "Valuation share count"):
            self.assertIn(f"| {label} | N/A |", report)

    def test_02c_securities_left_out_are_named_in_their_row(self):
        audit = _tsla_audit_output()
        audit.balance_sheet = audit.balance_sheet.model_copy(update={
            "marketable_securities": None, "uncounted_securities": [UncountedSecurities(label="Other investments", amount=80.0)]})
        report = render_prompt(
            "lead_synthesizer", "report/financial_audit_only.j2",
            ticker="TSLA", company_name="Tesla, Inc.", fiscal_year=2025, query_type="financial_audit_only",
            financial_audit=audit, p={}, notes=[], provenance="template_default", removed_sentences=0, cite=NullCiter(),
        )
        self.assertIn("| Marketable securities | N/A (not counted: Other investments ($80.0M)) |", report)

    def test_03_ingestion_parser_collapses_split_cells(self):
        html = """
        <table>
          <tr><td></td><td colspan="2">2025</td><td></td><td colspan="2">2024</td></tr>
          <tr><td>Total revenues</td><td>$</td><td>94,827</td><td></td><td>$</td><td>97,690</td></tr>
          <tr><td>Interest expense</td><td>(338</td><td>)</td><td></td><td>(350</td><td>)</td></tr>
          <tr><td>Net income</td><td>$</td><td>3,855</td><td></td><td>$</td><td>7,153</td></tr>
        </table>
        """
        table = BeautifulSoup(html, "html.parser").find("table")
        markdown, grid, _title = SECParser().table_to_markdown(table)
        self.assertIn("|  | 2025 | 2024 |", markdown)
        self.assertIn("| Total revenues | $94,827 | $97,690 |", markdown)
        self.assertIn("| Interest expense | (338) | (350) |", markdown)
        self.assertNotIn("Col_", markdown)
        self.assertEqual(len(grid), 4)
        self.assertTrue(all(len(r) == 3 for r in grid))

    def test_04_ingestion_parser_keeps_non_statement_tables(self):
        html = """
        <table>
          <tr><td>Name</td><td>Title</td></tr>
          <tr><td>Jane Doe</td><td>Chief Financial Officer</td></tr>
        </table>
        """
        table = BeautifulSoup(html, "html.parser").find("table")
        markdown, _grid, _title = SECParser().table_to_markdown(table)
        self.assertIn("| Name | Title |", markdown)
        self.assertIn("| Jane Doe | Chief Financial Officer |", markdown)


if __name__ == "__main__":
    unittest.main()
