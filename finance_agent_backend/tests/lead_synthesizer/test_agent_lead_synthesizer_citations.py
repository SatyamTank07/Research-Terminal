"""Cited research reports: inline markers <-> sources (lead synthesizer + report_citations)."""

import re
import unittest
from unittest.mock import patch

from app.agents.shared.citations import SourceChunk
from app.agents.shared.facts import FactList, fill_slots
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.lead_synthesizer.agent_lead_synthesizer import LeadSynthesizerAgent
from app.agents.specialized.lead_synthesizer.assemble import cite_prose
from tests.lead_synthesizer.report_fixtures import (
    FULL_PROSE,
    audit_with_provenance,
    moat_with_evidence,
    mock_dcf,
    mock_forecast,
    mock_llm,
    mock_risk,
)

MARKER = re.compile(r"\[\[(\d+)\]\]\(#cite-\1\)")


def _fake_resolver(ids):
    return {
        cid: SourceChunk(chunk_id=cid, document_id="doc-aapl-2025", chunk_index=i, ticker="AAPL", fiscal_year=2025,
                         item="Item 8", breadcrumb=f"Apple Inc. (AAPL) > Item 8 > {cid}")
        for i, cid in enumerate(ids)
    }


class TestSynthesizerCitations(unittest.TestCase):
    def setUp(self):
        self.synth = LeadSynthesizerAgent()
        patcher = patch("app.agents.shared.citations.resolve_chunk_metadata", side_effect=_fake_resolver)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _report(self, **overrides):
        kwargs = dict(
            business_moat=moat_with_evidence(), financial_audit=audit_with_provenance(),
            forecast=mock_forecast(), dcf_valuation=mock_dcf(), risk_audit=mock_risk(),
        )
        kwargs.update(overrides)
        with patch.object(self.synth, "_get_llm", return_value=mock_llm(FULL_PROSE)):
            return self.synth.synthesize(ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025, **kwargs)

    def test_markers_and_sources_are_a_bijection(self):
        report = self._report()
        numbers = {int(n) for n in MARKER.findall(report.full_markdown_report)}
        self.assertTrue(numbers)
        self.assertEqual(numbers, set(range(1, len(report.sources) + 1)))
        self.assertEqual([s.n for s in report.sources], list(range(1, len(report.sources) + 1)))
        self.assertEqual({s.kind for s in report.sources}, {"verbatim", "derived", "market"})

    def test_only_cells_with_a_value_are_cited(self):
        def label(md, text):
            """The label cell of the first table row that starts with `text`."""
            return next(line for line in md.splitlines() if line.startswith(f"| {text}")).split(" | ")[0]

        rows = ("**Base-Case DCF Fair Value / Share**", "Current Share Price", "Net Debt", "Total debt", "Net debt (",
                "Net debt / EBITDA")
        known = self._report().full_markdown_report
        for text in rows:
            self.assertRegex(label(known, text), MARKER, text)

        audit = audit_with_provenance()
        audit.balance_sheet = audit.balance_sheet.model_copy(update={"total_debt": None, "net_debt": None})
        audit.solvency_and_liquidity_ratios = audit.solvency_and_liquidity_ratios.model_copy(
            update={"net_debt_to_ebitda": None})
        dcf = mock_dcf().model_copy(update={
            "net_debt": None, "implied_fair_value_per_share": None, "current_share_price": None})
        unknown = self._report(financial_audit=audit, dcf_valuation=dcf).full_markdown_report
        for text in rows:
            self.assertNotRegex(label(unknown, text), MARKER, text)
        self.assertRegex(label(unknown, "Cash & equivalents"), MARKER)
        self.assertIn("_Debt, cash and share count from the audited balance sheet_", known)
        self.assertNotIn("_Debt, cash and share count from the audited balance sheet_", unknown)

    def test_a_reported_zero_keeps_its_marker(self):
        audit = audit_with_provenance()
        audit.balance_sheet = audit.balance_sheet.model_copy(update={"total_debt": 0.0})
        md = self._report(financial_audit=audit).full_markdown_report
        self.assertRegex(next(line for line in md.splitlines() if line.startswith("| Total debt")), MARKER)

    def test_prose_figures_are_attributed(self):
        md = self._report().full_markdown_report
        self.assertRegex(md, r"free cash flow was \$98\.8B(\[\[\d+\]\]\(#cite-\d+\))+\.")

    def test_verbatim_quotes_become_sources(self):
        report = self._report()
        quotes = {s.quote for s in report.sources if s.kind == "verbatim"}
        self.assertIn("The Company is subject to complex and changing laws and regulations worldwide", quotes)
        self.assertIn("The Company faces substantial competition from Android OEMs", quotes)
        verbatim = next(s for s in report.sources if s.kind == "verbatim")
        self.assertEqual(verbatim.document_id, "doc-aapl-2025")
        self.assertEqual(len(verbatim.chunks), 1)

    def test_structured_fields_and_prompt_context_carry_no_markers(self):
        report = self._report()
        for text in (
            report.executive_summary,
            report.three_pillar_thesis.pillar_1_business_moat,
            report.three_pillar_thesis.pillar_2_financial_durability,
            report.three_pillar_thesis.pillar_3_valuation_asymmetry,
        ):
            self.assertNotIn("#cite-", text)
        context = render_prompt(
            "lead_synthesizer", "prompt_lead_synthesizer.j2", ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025,
            query_type="full_10k_report", financial_audit=audit_with_provenance(), business_moat=moat_with_evidence(),
            risk_audit=mock_risk(), forecast=mock_forecast(), dcf_valuation=mock_dcf(),
        )
        self.assertNotIn("#cite-", context)

    def test_citation_failure_publishes_report_without_markers(self):
        target = "app.agents.specialized.lead_synthesizer.report_citations.ReportCiter.figure_entries"
        with patch(target, side_effect=RuntimeError("boom")):
            report = self._report()
        self.assertNotIn("#cite-", report.full_markdown_report)
        self.assertEqual(report.sources, [])
        self.assertIn("Filing citations could not be built", report.full_markdown_report)

    def test_audit_rows_on_the_same_statement_share_a_marker(self):
        md = self._report(query_type="financial_audit_only").full_markdown_report
        found = re.search(r"\| Revenue(\[\[\d+\]\]\(#cite-\d+\)) \|", md)
        self.assertIsNotNone(found)
        self.assertIn(f"| Operating income{found.group(1)} |", md)
        self.assertRegex(md, r"\| Cash & equivalents\[\[\d+\]\]\(#cite-\d+\) \|")

    def test_computed_valuation_figures_get_no_misattributed_marker(self):
        # Rounded computed figures that, before unit-aware attribution, collided with unrelated statement rows.
        dcf, forecast = mock_dcf(), mock_forecast()
        sentence = (f"Terminal growth is {dcf.terminal_growth_rate * 100:.1f}% while revenue compounds "
                    f"at {forecast.revenue_cagr_pct:.1f}%.")
        prose = FULL_PROSE.model_copy(update={
            "valuation_commentary": "Terminal growth is {dcf_terminal_growth} while revenue compounds at "
                                    "{forecast_revenue_cagr}."})
        with patch.object(self.synth, "_get_llm", return_value=mock_llm(prose)):
            md = self.synth.synthesize(
                ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025, business_moat=moat_with_evidence(),
                financial_audit=audit_with_provenance(), forecast=mock_forecast(), dcf_valuation=dcf,
                risk_audit=mock_risk(),
            ).full_markdown_report
        self.assertIn(sentence, md)

    def test_lookup_failure_publishes_stripped_report_with_note(self):
        with patch("app.agents.shared.citations.resolve_chunk_metadata", side_effect=RuntimeError("db down")):
            report = self._report(query_type="business_moat_only")
        md = report.full_markdown_report
        self.assertNotIn("#cite-", md)
        self.assertEqual(report.sources, [])
        self.assertIn("Filing citations could not be built for this report.", md)
        self.assertNotIn("Every numbered marker in this report opens", md)

    def test_evidence_note_shown_when_citations_resolve(self):
        md = self._report(query_type="business_moat_only").full_markdown_report
        self.assertIn("Every numbered marker in this report opens the cited passage of the 10-K", md)

    def test_risk_detail_lines_keep_their_line_breaks(self):
        md = self._report().full_markdown_report
        self.assertIn("- **Filing-stated mitigation**: None stated in the filing\n- **Model lines hit**", md)

    def test_strategist_and_risk_lines_are_marked(self):
        md = self._report().full_markdown_report
        self.assertRegex(md, r"- Android OEMs\[\[\d+\]\]\(#cite-\d+\)")
        self.assertRegex(md, r"\*\*Disclosure\*\*: Global regulatory enforcement[^\n]*\[\[\d+\]\]\(#cite-\d+\)")
        self.assertRegex(md, r"\| Current Share Price\[\[\d+\]\]\(#cite-\d+\) \|")


class TestFactSlotCitations(unittest.TestCase):
    """A filled slot is cited from its own fact's source, never from a row that happens to share its value."""

    def setUp(self):
        self.facts = FactList()
        # Two balance-sheet rows with the same value, in different filings' tables.
        self.facts.add("cash_FY2024", "Cash, FY2024", 1000.0, "usd_m", 2024, ("field", "cash_and_equivalents", 2024))
        self.facts.add("cash_FY2025", "Cash, FY2025", 1000.0, "usd_m", 2025, ("field", "cash_and_equivalents", 2025))
        self.facts.add("wacc", "Discount rate", 9.06, "pct")  # computed: no source

    def _cite(self, template):
        prose = {"executive_summary": fill_slots(template, self.facts)}
        return cite_prose(prose, 2025, {"financial_audit": audit_with_provenance()}, [],
                          slots={"executive_summary": template}, facts=self.facts)

    def test_a_filled_slot_takes_the_marker_of_its_own_row_and_year(self):
        citer, cited = self._cite("Cash was {cash_FY2024} a year earlier and {cash_FY2025} now.")
        fy24, fy25 = citer.field("cash_and_equivalents", 2024), citer.field("cash_and_equivalents", 2025)
        self.assertTrue(fy24 and fy25)
        self.assertNotEqual(fy24, fy25)
        self.assertEqual(cited["executive_summary"], f"Cash was $1.0B{fy24} a year earlier and $1.0B{fy25} now.")

    def test_a_computed_fact_gets_no_marker(self):
        _, cited = self._cite("The discount rate is {wacc}.")
        self.assertEqual(cited["executive_summary"], "The discount rate is 9.1%.")

    def test_prose_without_slots_keeps_the_attribution_by_value(self):
        citer = cite_prose({"executive_summary": "Cash is ample."}, 2025, {"financial_audit": audit_with_provenance()},
                           [], slots={}, facts=self.facts)[1]
        self.assertEqual(citer["executive_summary"], "Cash is ample.")

class TestEveryAuditFactIsMapped(unittest.TestCase):
    def test_every_audit_fact_field_has_its_statements(self):
        from app.agents.specialized.financial_auditor import facts as audit
        from app.agents.specialized.lead_synthesizer.report_citations import ROW_STATEMENTS
        fields = {line[0] for name in dir(audit) if name.endswith("_LINES") and name != "CHANGE_LINES"
                  for line in getattr(audit, name)}
        self.assertEqual(sorted(fields - set(ROW_STATEMENTS)), [])

