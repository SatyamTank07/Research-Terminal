"""Write-step rules: what the prose screen removes and how every prose field is backed up."""

import json
import re
import unittest

from app.agents.shared.facts import FactList
from app.agents.specialized.lead_synthesizer.write import (
    PROSE_FIELDS,
    drop_sentences,
    fill_empty_prose,
    render_write_prompts,
    run_facts,
    screen_prose,
    verified_quotes,
    strip_layout,
    write_fallback_prose,
)
from tests.lead_synthesizer.report_fixtures import (
    mock_audit,
    mock_dcf,
    mock_forecast,
    mock_moat,
    mock_risk,
    moat_with_evidence,
)

QUOTE = "The Company recorded net sales of $15.2 billion in Greater China during the year."
YOY_TEXT = "Supply risk rose year-over-year. Demand stays strong."


class TestProseScreen(unittest.TestCase):
    def test_dropped_sentences_keep_the_bullet_prefix(self):
        text = "- Margins held. Compared to the prior year it improved.\n- Cash is ample."
        self.assertEqual(drop_sentences(text, re.compile("prior year").search), "- Margins held.\n- Cash is ample.")

    def test_headings_tables_and_code_fences_are_stripped_from_prose(self):
        text = "## Heading\nThe moat holds.\n| a | b |\n```\nCash is ample."
        self.assertEqual(strip_layout(text), "The moat holds.\n\nCash is ample.")

    def test_year_over_year_risk_claims_are_removed_only_without_a_baseline(self):
        raw = {"risk_commentary": YOY_TEXT}
        with_baseline = screen_prose(raw, FactList(), (), mock_risk()).prose
        no_baseline = screen_prose(raw, FactList(), (), mock_risk().model_copy(update={"disclosure_changes": None})).prose
        self.assertEqual(with_baseline["risk_commentary"], YOY_TEXT)
        self.assertEqual(no_baseline["risk_commentary"], "Demand stays strong.")

    def test_typed_figures_are_removed_and_counted(self):
        raw = {"valuation_commentary": "Fair value is $123.45 per share. The moat is wide."}
        with self.assertNoLogs("finance_agent.agents.lead_synthesizer", "WARNING"):
            screened = screen_prose(raw, FactList(), (), None)
        self.assertEqual((screened.prose["valuation_commentary"], screened.removed), ("The moat is wide.", 1))

    def test_an_invented_report_date_is_removed(self):
        prose = screen_prose({"executive_summary": "The report date is today. The moat is wide."}, FactList(), (), None).prose
        self.assertEqual(prose["executive_summary"], "The moat is wide.")


class TestUnknownLinesInTheReport(unittest.TestCase):
    """The report's prose makes no claim about a line the audit could not read."""

    def setUp(self):
        audit = mock_audit()
        audit.balance_sheet.total_debt = audit.balance_sheet.net_debt = None
        audit.not_read = "**Not Read** We could not read long term debt (FY2025)."
        self.audit, self.facts = audit, run_facts(audit, None, None)

    def screen(self, **raw):
        return screen_prose(raw, self.facts, (), None, audited_year=2025)

    def test_a_claim_about_unknown_debt_is_removed_and_counted(self):
        screened = self.screen(executive_summary="The company carries no debt. The moat holds.",
                               valuation_commentary="Net debt is unknown, so no fair value is stated.")
        self.assertEqual(screened.prose["executive_summary"], "The moat holds.")
        self.assertEqual(screened.prose["valuation_commentary"], "Net debt is unknown, so no fair value is stated.")
        self.assertEqual(screened.counts.baseless_claims, 1)

    def test_a_field_that_names_risks_and_a_report_without_an_audit_are_left_alone(self):
        self.assertEqual(self.screen(bear_case_commentary="A bear case stresses leverage.").prose["bear_case_commentary"],
                         "A bear case stresses leverage.")
        prose = screen_prose({"executive_summary": "It carries no debt."}, FactList(), (), None).prose
        self.assertEqual(prose["executive_summary"], "It carries no debt.")

    def test_the_prompt_names_the_unknown_lines_and_what_was_not_read(self):
        def context(audit):
            artifacts = dict(financial_audit=audit, business_moat=None, forecast=None, dcf_valuation=None, risk_audit=None)
            return render_write_prompts("AAPL", "Apple Inc.", 2025, [2025], "financial_audit_only", None, False, [],
                                        artifacts, run_facts(audit, None, None))[0]
        unknown = context(self.audit)
        named = next(text for text in unknown.splitlines() if "We have no FY2025 figure for: " in text)
        self.assertIn("total debt", named)
        self.assertIn("net debt", named)
        self.assertIn(self.audit.not_read, unknown)


class TestRunFacts(unittest.TestCase):
    def setUp(self):
        self.facts = run_facts(mock_audit(), mock_forecast(), mock_dcf())

    def test_a_slot_from_each_agent_fills_in_one_field(self):
        raw = {"executive_summary": "Free cash flow was {free_cash_flow_FY2025}; revenue compounds at "
                                    "{forecast_revenue_cagr}; the discount rate is {wacc}."}
        screened = screen_prose(raw, self.facts, (), None)
        self.assertNotIn("{", screened.prose["executive_summary"])
        self.assertEqual(screened.slots["executive_summary"], raw["executive_summary"])

    def test_a_slot_from_an_agent_that_did_not_run_drops_its_sentence(self):
        audit_only = run_facts(mock_audit(), None, None)
        raw = {"executive_summary": "Free cash flow was {free_cash_flow_FY2025}. The discount rate is {wacc}."}
        prose = screen_prose(raw, audit_only, (), None).prose
        self.assertEqual(prose["executive_summary"], "Free cash flow was $98.8B.")

    def test_a_moat_only_report_can_state_a_segment_figure(self):
        facts = run_facts(None, None, None, moat_with_evidence())
        raw = {"business_commentary": "The Americas brought in {segment_americas_revenue_FY2025}, "
                                      "{segment_americas_revenue_share_FY2025} of revenue."}
        self.assertEqual(screen_prose(raw, facts, (), None).prose["business_commentary"],
                         "The Americas brought in $178.4B, 42.9% of revenue.")

    def test_a_figure_copied_from_a_table_drops_its_sentence(self):
        raw = {"earnings_quality_commentary": "Free cash flow was $98,767M. Earnings are core earnings."}
        self.assertEqual(screen_prose(raw, self.facts, (), None).prose["earnings_quality_commentary"],
                         "Earnings are core earnings.")

    def test_a_figure_inside_a_verified_quote_is_kept_and_an_unverified_one_is_not(self):
        risk = mock_risk()
        first = risk.identified_risks[0]
        evidence = first.evidence[0].model_copy(update={"quote": QUOTE})
        risk = risk.model_copy(update={"identified_risks": [
            first.model_copy(update={"evidence": [evidence]}), *risk.identified_risks[1:]]})
        quotes = verified_quotes(None, risk)
        self.assertIn(QUOTE, quotes)
        raw = {"risk_commentary": 'The filing warns of "net sales of $15.2 billion in Greater China". '
                                  'The filing warns of "net sales of $19.9 billion in Greater China".'}
        self.assertEqual(screen_prose(raw, self.facts, quotes, None).prose["risk_commentary"],
                         'The filing warns of "net sales of $15.2 billion in Greater China".')


class TestSynthesisRepair(unittest.TestCase):
    def test_one_repair_call_across_fields_and_the_date_screen_applies_to_rewrites(self):
        facts = run_facts(mock_audit(), mock_forecast(), mock_dcf())
        raw = {"executive_summary": "Free cash flow was $98.8B. The moat holds.",
               "valuation_commentary": "The discount rate is 9.1%."}
        prompts = []

        def repair(prompt):
            prompts.append(prompt)
            return json.dumps({"rewrites": ["Free cash flow was {free_cash_flow_FY2025}.",
                                            "The report date is today. The discount rate is {wacc}."]})
        screened = screen_prose(raw, facts, (), None, repair=repair)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(screened.prose["executive_summary"], "Free cash flow was $98.8B. The moat holds.")
        self.assertTrue(screened.prose["valuation_commentary"].startswith("The discount rate is "))
        self.assertNotIn("report date", screened.prose["valuation_commentary"])
        self.assertEqual(screened.removed, 0)
        self.assertEqual((screened.counts.sentences, screened.counts.removed, screened.counts.lost), (3, 2, 0))

    def test_dates_and_baseless_year_claims_are_counted_apart_and_no_prose_has_no_counts(self):
        raw = {"risk_commentary": "# Risks\nThe report date is today. Litigation risk rose year-over-year. Risk is high."}
        risk = mock_risk().model_copy(update={"disclosure_changes": None})
        counts = screen_prose(raw, FactList(), (), risk).counts
        self.assertEqual((counts.sentences, counts.baseless_claims, counts.invented, counts.lost), (3, 2, 0, 2))
        self.assertIsNone(screen_prose({}, FactList(), (), risk).counts)

    def test_an_open_moat_leaves_no_verdict_in_any_field_or_rewrite(self):
        facts = run_facts(mock_audit(), mock_forecast(), mock_dcf())
        raw = {"executive_summary": "It has no moat. It sells phones, but its moat is unproven. Free cash flow was $98.8B.",
               "risk_commentary": "Switching costs are low. It competes with Samsung."}
        reply = json.dumps({"rewrites": ["Free cash flow was {free_cash_flow_FY2025}, but it has no competitive advantage."]})
        screened = screen_prose(raw, facts, (), None, repair=lambda prompt: reply, moat_is_open=True)
        self.assertEqual(screened.prose["executive_summary"], "It sells phones. Free cash flow was $98.8B.")
        self.assertEqual(screened.prose["risk_commentary"], "It competes with Samsung.")
        counts = screened.counts  # five written: two gone, one cut short, one brought back by the repair
        self.assertEqual((counts.sentences, counts.baseless_claims, counts.known_figures, counts.lost), (5, 3, 1, 2))

    def test_a_sentence_cut_short_and_then_removed_for_its_figure_is_counted_once(self):
        raw = {"executive_summary": "Revenue was $987.6B, but it has no moat."}
        counts = screen_prose(raw, FactList(), (), None, moat_is_open=True).counts
        self.assertEqual((counts.sentences, counts.removed, counts.baseless_claims, counts.lost), (1, 1, 0, 1))

    def test_a_moat_with_a_finding_is_the_writers_to_describe(self):
        raw = {"executive_summary": "The analysis found no moat."}
        self.assertEqual(screen_prose(raw, FactList(), (), None).prose["executive_summary"], raw["executive_summary"])

    def test_fallback_prose_uses_the_slot_format(self):
        fallback = write_fallback_prose("AAPL", "Apple Inc.", 2025, None, mock_audit(), None, None, None)
        self.assertIn("free cash flow of $98.8B", fallback["pillar_2_financial_durability"])
        self.assertIn("net cash is $33.8B", fallback["pillar_2_financial_durability"])

    def test_fallback_prose_says_when_free_cash_flow_or_cash_is_unknown(self):
        audit = mock_audit()
        audit.multi_year_history[-1].free_cash_flow = None
        audit.balance_sheet.net_debt = audit.balance_sheet.cash_and_equivalents = None
        pillar = write_fallback_prose("AAPL", "Apple Inc.", 2025, None, audit, None, None, None)["pillar_2_financial_durability"]
        self.assertIn("unknown free cash flow (a cash flow line could not be read or confirmed)", pillar)
        self.assertIn("net debt is unknown (the cash line could not be read or confirmed)", pillar)


class TestSynthesisContext(unittest.TestCase):
    def test_the_context_shows_the_facts_and_the_upstream_prose_in_slot_form(self):
        audit = mock_audit().model_copy(update={
            "auditor_summary": "**Earnings Quality** Net income was $112.0B.",
            "auditor_summary_slots": "**Earnings Quality** Net income was {net_income_FY2025}.",
        })
        facts = run_facts(audit, mock_forecast(), mock_dcf())
        context, _ = render_write_prompts(
            ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025, available_fiscal_years=[2025],
            query_type="full_10k_report", user_query="q", year_substituted=False, pipeline_notes=[],
            artifacts=dict(business_moat=None, financial_audit=audit, forecast=mock_forecast(),
                           dcf_valuation=mock_dcf(), risk_audit=None),
            facts=facts,
        )
        self.assertIn("Net income was {net_income_FY2025}.", context)
        self.assertNotIn("Net income was $112.0B.", context)
        self.assertIn("{free_cash_flow_FY2025}: Free cash flow, FY2025 = $98.8B", context)
        self.assertIn("{wacc}: Discount rate applied", context)


class TestProseFallback(unittest.TestCase):
    def test_every_field_the_llm_left_empty_takes_its_fallback(self):
        fallback = write_fallback_prose(
            "AAPL", "Apple Inc.", 2025, business_moat=mock_moat(), financial_audit=mock_audit(),
            forecast=mock_forecast(), dcf_valuation=mock_dcf(), risk_audit=mock_risk(),
        )
        prose = fill_empty_prose({"executive_summary": "LLM summary.", "bottom_line": None}, fallback)
        self.assertEqual(set(prose), set(PROSE_FIELDS))
        self.assertEqual(prose["executive_summary"], "LLM summary.")
        self.assertEqual(prose["bottom_line"], fallback["bottom_line"])
        for key in ("pillar_1_business_moat", "pillar_2_financial_durability", "pillar_3_valuation_asymmetry"):
            self.assertTrue(prose[key])

    def test_a_missing_analysis_is_stated_as_unavailable(self):
        fallback = write_fallback_prose("AAPL", "Apple Inc.", 2025, None, None, None, None, None)
        self.assertEqual(fallback["pillar_3_valuation_asymmetry"], "The DCF valuation is unavailable for this report.")
        self.assertEqual(fallback["executive_summary"], "Apple Inc. (AAPL), FY2025 Form 10-K.")
