"""Tests for the deterministic-first Financial Auditor Agent (mocked LLM, zero external API calls).

Validates:
1. The judge's system prompt contract and the LLM call settings.
2. Deterministic mode: parsed statements produce the baseline audit when the judge proposes nothing, or fails.
3. Cited proposals: corrections and one-offs printed in a shown table are applied and logged; the rest are rejected.
4. The judge reads the target statements and the footnote tables, each with its chunk id.
5. One unread line is a named gap, in a tagged filing and in one read by its row names.
6. No statement tables, no revenue, or a balance sheet that does not balance: the agent fails with the reason.
7. The tagged extraction is read first; the names extractor reads the whole filing when the target filing has no
   tagged facts or the tagged extraction fails.
"""

import copy
import json
import re
import unittest
from unittest.mock import patch

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor import FinancialAuditOutput, FinancialAuditorAgent
from app.agents.specialized.financial_auditor.agent_financial_auditor import (
    JUDGE_FAILED_NOTE,
    LLM_MAX_RETRIES,
    TAGGED_LAYERS,
)
from app.agents.specialized.financial_auditor.context import (
    ExtractionResult,
    build_statement_grids,
    extract_audit_inputs,
    resolve_audit_window,
)
from app.agents.specialized.financial_auditor.write import SUMMARY_LABELS
from app.services.statement_tree import StatementChunk, TreeArc, TreeFact, build_tree
from app.config import settings
from app.services.ai_gateway import DEFAULT_CHAT_MODEL
from tests.statement_fixtures import tsla_payloads

AGENT_MODULE = "app.agents.specialized.financial_auditor.agent_financial_auditor"
FETCH = f"{AGENT_MODULE}.fetch_statement_tables"
FOOTNOTES = f"{AGENT_MODULE}.fetch_footnote_tables"
DEBT_NOTES = f"{AGENT_MODULE}.fetch_debt_note_tables"
SUPPORTING = f"{AGENT_MODULE}.fetch_supporting_tables"
COMPLETE = f"{AGENT_MODULE}.complete_json"
TAGGED = f"{AGENT_MODULE}.extract_tagged"
TREE = f"{AGENT_MODULE}.load_tree"
NAMES = f"{AGENT_MODULE}.extract_audit_inputs"
NO_TAGGED_FILING = ExtractionResult(fiscal_year=2025, extractor="tagged")  # no tree: no field was read

SUMMARY_SLOTS = (
    "**Earnings Quality** Operating income fell to {operating_income_FY2025}.\n\n"
    "**Cash Flow Durability** FCF {free_cash_flow_FY2025}.\n\n"
    "**Margins & Cost Structure** Operating margin {operating_margin_FY2025}.\n\n"
    "**Balance Sheet & Returns** Net cash {net_cash_FY2025}.\n\n"
    "**Forensic Findings & Monitoring** Share count growth {period_end_share_growth_FY2025}."
)
SUMMARY = (
    "**Earnings Quality** Operating income fell to $4.4B.\n\n**Cash Flow Durability** FCF $6.2B.\n\n"
    "**Margins & Cost Structure** Operating margin 4.6%.\n\n**Balance Sheet & Returns** Net cash $35.7B.\n\n"
    "**Forensic Findings & Monitoring** Share count growth 16.6%."
)
CREDITS = {"fiscal_year": 2025, "label": "Automotive regulatory credits", "amount": 1993.0,
           "direction": "inflated_reported_earnings", "affects": "operating_income",
           "rationale": "Non-core credit sales", "source_chunk_id": "tsla-is"}
RESTRUCTURING_NOTE = {"chunk_id": "tsla-restructuring", "item": "Item 8", "sub_section": "Restructuring",
                      "table_markdown": "| Restructuring and other | 684 | 447 |"}


def credits_tree():
    """The FY2025 filing's tags as far as the one-offs need them: the credits are part of revenue."""
    role, statement = "http://exco.com/role/income", "tsla-is"
    values = {"OperatingIncomeLoss": 4355.0, "Revenues": 94827.0, "RegulatoryCredits": 1993.0}
    labels = {"RegulatoryCredits": CREDITS["label"]}
    facts = [TreeFact(name, value * 1e6, "2025-01-01", "2025-12-31", {}, "iso4217:USD", -6, False, f"{value:,.0f}", statement,
                      labels.get(name, name), "") for name, value in values.items()]
    arcs = [TreeArc("presentation", role, "Income", name, order, None, None) for order, name in enumerate(values)]
    arcs += [TreeArc("calculation", role, parent, child, 1.0, 1.0, None)
             for parent, child in (("OperatingIncomeLoss", "Revenues"), ("Revenues", "RegulatoryCredits"))]
    return build_tree(facts, arcs, [StatementChunk(statement, "income_statement", "", 10)], "2025-12-31")


def _reply(**fields):
    return json.dumps({"restatement_notes": [], **fields})


WRITE_REPLY = json.dumps({"auditor_summary": SUMMARY_SLOTS})


def _unparsable_tables():
    """Statement tables without an income statement: the names extractor reads nothing."""
    tables = tsla_payloads()
    tables["income_statement"] = []
    return tables


def _unnamed_revenue_tables():
    """Statement tables whose revenue line has a name the parser does not know."""
    tables = tsla_payloads()
    for table in tables["income_statement"]:
        table["table_markdown"] = table["table_markdown"].replace("| Total revenues |", "| Billings |").replace(
            "| Revenues |", "| Billings by line |")
    return tables


def _tagged_tsla(filing_year=2025):
    """The TSLA fixture's fields as a tagged extraction read from the `filing_year` filing."""
    result = copy.deepcopy(extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025,
                                                resolve_audit_window(2025, None)))
    result.extractor = "tagged"
    for entry in result.field_provenance.values():
        entry["filing_year"] = filing_year
    return result


def _without(extraction, year, *fields):
    """The extraction after its maths, position or confidence step left `fields` of `year` as gaps."""
    for name in fields:
        extraction.annual[year].pop(name, None)
        extraction.balance[year].pop(name, None)
        extraction.field_provenance[f"FY{year}.{name}"] = {"status": "gap: low confidence", "filing_year": 2025}
        if name in ("weighted_diluted_shares",):
            extraction.annual[year].pop("diluted_weighted_shares", None)
    extraction.years = []
    return extraction


def _run(reply=None, tables=None, footnotes=(), judge_error=None, write=WRITE_REPLY,
         debt_notes=(), tagged=NO_TAGGED_FILING, tree=credits_tree, **audit_kwargs):
    """Runs the agent with fetched tables and mocked LLM calls; returns (output, judge, write mocks).
    `tagged` is the tagged extraction's result, or an exception it raises (default: the filing has no tagged facts);
    `tree` loads the filing's tags for the one-offs."""
    judge_kwargs = {"side_effect": judge_error} if judge_error else {"return_value": reply or _reply()}
    tagged_kwargs = {"side_effect": tagged} if isinstance(tagged, Exception) else {"return_value": tagged}
    with patch(TAGGED, **tagged_kwargs), patch(TREE, side_effect=lambda *_: tree()), \
            patch(FETCH, return_value=tsla_payloads() if tables is None else tables), \
            patch(FOOTNOTES, return_value=list(footnotes)), \
            patch(DEBT_NOTES, return_value=list(debt_notes)), \
            patch(SUPPORTING, return_value=[]), \
            patch.object(FinancialAuditorAgent, "_run_judgement_llm", **judge_kwargs) as judge, \
            patch.object(FinancialAuditorAgent, "_run_write_llm", return_value=write) as writer:
        output = FinancialAuditorAgent().audit(
            ticker=audit_kwargs.pop("ticker", "tsla"), fiscal_year=2025, **audit_kwargs
        )
    return output, judge, writer


class TestPromptAndCalls(unittest.TestCase):
    def test_the_system_prompt_is_the_judge_contract_without_tools_or_summary(self):
        prompt = FinancialAuditorAgent().get_system_prompt()
        for marker in ["Senior Forensic CPA", "You have no tools", "normalization_adjustments", "source_chunk_id",
                       "A separate step writes the auditor summary"]:
            self.assertIn(marker, prompt)
        for absent in ["refine_financial_audit_tool", "audit_financial_metrics_tool", "retrieve_10k_tables_tool",
                       "<auditor_summary_contract>", '"auditor_summary"']:
            self.assertNotIn(absent, prompt)
        self.assertEqual(prompt, render_prompt("financial_auditor", "prompt_financial_auditor.j2"))

    def test_the_write_step_is_one_json_call_without_the_judge_prompt(self):
        with patch(COMPLETE, return_value="{}") as complete:
            FinancialAuditorAgent()._run_write_llm("final audit", None)
        self.assertEqual(complete.call_args.kwargs["max_tokens"], 1_500)
        self.assertEqual(complete.call_args.args[0], DEFAULT_CHAT_MODEL)
        self.assertNotIn("system_prompt", complete.call_args.kwargs)

    def test_the_judge_is_one_json_call_with_the_system_prompt(self):
        agent = FinancialAuditorAgent()
        with patch(COMPLETE, return_value="{}") as complete:
            agent._run_judgement_llm("query", None)
        self.assertEqual(complete.call_args.kwargs["system_prompt"], agent.get_system_prompt())
        self.assertEqual(complete.call_args.kwargs["max_tokens"], 4_000)
        self.assertEqual(complete.call_args.args[0], settings.AUDIT_JUDGE_MODEL)
        self.assertEqual(complete.call_args.kwargs["max_retries"], LLM_MAX_RETRIES)


class TestDeterministicMode(unittest.TestCase):
    def test_parsed_statements_give_the_baseline_when_the_judge_proposes_nothing(self):
        result, _, _ = _run()

        self.assertIsInstance(result, FinancialAuditOutput)
        self.assertEqual(result.ticker, "TSLA")
        self.assertEqual([h.fiscal_year for h in result.multi_year_history], [2023, 2024, 2025])

        bs = result.balance_sheet
        self.assertEqual(bs.marketable_securities, 27546.0)
        self.assertEqual(bs.net_debt, -35683.0)
        self.assertEqual(bs.valuation_shares_outstanding, 3751.0)
        self.assertAlmostEqual(result.profitability_and_return_ratios.effective_tax_rate_pct, 26.96, places=2)
        self.assertEqual(result.multi_year_history[-1].net_income, 3794.0)
        self.assertAlmostEqual(result.multi_year_history[-1].gross_margin_pct, 18.03, places=2)

        codes = {f.code for f in result.forensic_findings}
        self.assertTrue({"SHARE_DILUTION", "CAPEX_DRIVEN_FCF", "TAX_ANOMALY", "SBC_INTENSITY"} <= codes)
        self.assertNotIn("DATA_QUALITY", codes)

        dq = result.data_quality
        self.assertEqual(dq.extraction_mode, "deterministic")
        self.assertEqual(dq.completeness_score, 1.0)
        self.assertIn("No refinement requested by the auditor; deterministic baseline retained.", dq.reconciliation_log)
        self.assertIn("FY2025.revenue", dq.field_provenance)

        self.assertIn("| Total revenues | 94,827 | 97,690 | 96,773 |", result.income_statement_markdown_table)
        self.assertNotIn("Col_", result.balance_sheet_markdown_table)
        self.assertEqual(result.restatement_notes,
                         ["Single filing available; cross-filing restatement review not possible."])
        self.assertEqual({c["chunk_id"] for c in result.citations}, {"tsla-is", "tsla-bs", "tsla-cf"})
        self.assertEqual(result.auditor_summary, SUMMARY)

    def test_a_failed_judge_call_keeps_the_baseline_and_the_write_step_is_told(self):
        result, _, writer = _run(judge_error=RuntimeError("API timeout"))
        self.assertEqual(result.data_quality.extraction_mode, "deterministic")
        self.assertEqual(result.balance_sheet.net_debt, -35683.0)
        self.assertEqual(result.data_quality.reconciliation_log, [JUDGE_FAILED_NOTE])  # not "no refinement requested"
        self.assertIn(JUDGE_FAILED_NOTE, writer.call_args.args[0])
        self.assertEqual(result.auditor_summary, SUMMARY)

    def test_the_judges_restatement_notes_replace_the_code_notes(self):
        result, _, writer = _run(_reply(restatement_notes=["FY2024 revenue was reclassified."]))
        self.assertEqual(result.restatement_notes, ["FY2024 revenue was reclassified."])
        self.assertIn("- FY2024 revenue was reclassified.", writer.call_args.args[0])


class TestWriteStep(unittest.TestCase):
    def test_the_summary_is_written_over_the_audit_after_the_screens(self):
        result, _, writer = _run(_reply(normalization_adjustments=[CREDITS]))
        prompt = writer.call_args.args[0]
        self.assertTrue(prompt.startswith("Write the auditor summary for the TSLA FY2025 audit"))
        self.assertIn("Normalized FY2025 operating income: removed 'Automotive regulatory credits'", prompt)
        self.assertIn("{normalized_operating_income_FY2025}: Normalized operating income, FY2025 = $2.4B", prompt)
        self.assertIn("{one_off_1_FY2025}: One-off: Automotive regulatory credits (inflated reported operating income), "
                      "FY2025 = $2.0B", prompt)
        self.assertEqual(result.auditor_summary, SUMMARY)
        self.assertEqual(result.auditor_summary_slots, SUMMARY_SLOTS)

    def test_a_rejected_one_off_reaches_the_write_step_as_rejected(self):
        _, _, writer = _run(_reply(normalization_adjustments=[{**CREDITS, "source_chunk_id": None}]))
        self.assertIn("- Rejected normalization FY2025 'Automotive regulatory credits': no source table cited.",
                      writer.call_args.args[0])

    def test_sentences_with_typed_figures_or_unknown_slots_are_removed(self):
        reply = json.dumps({"auditor_summary": "**Earnings Quality** Net income was {net_income_FY2025}. ROIC hit "
                                               "87.3%. Margin was {invented_margin_FY2025}."})
        result, _, _ = _run(write=reply)
        self.assertEqual(result.auditor_summary, "**Earnings Quality** Net income was $3.8B.")
        self.assertEqual(result.auditor_summary_slots, "**Earnings Quality** Net income was {net_income_FY2025}.")

    def test_an_empty_write_reply_takes_the_code_summary(self):
        result, _, _ = _run(write="{}")
        self.assertEqual([p.split("**")[1] for p in result.auditor_summary.split("\n\n")], list(SUMMARY_LABELS))
        self.assertIn("net cash position of $35.7B", result.auditor_summary)
        self.assertEqual(result.auditor_summary_slots, "")


class TestCitedProposals(unittest.TestCase):
    def test_cited_corrections_and_one_offs_are_applied_and_logged(self):
        result, _, _ = _run(_reply(
            normalization_adjustments=[CREDITS],
            corrections=[{"target": "balance_sheet", "fiscal_year": 2025, "field": "current_liabilities",
                          "value": 31714.0, "reason": "Confirmed against balance sheet", "source_chunk_id": "tsla-bs"}],
        ))

        fy25 = result.earnings_quality[-1]
        self.assertEqual(fy25.normalized_operating_income, 2362.0)
        self.assertEqual([a.label for a in fy25.adjustments], ["Automotive regulatory credits"])
        log = " ".join(result.data_quality.reconciliation_log)
        self.assertIn("Normalized FY2025 operating income", log)
        self.assertIn("Corrected balance_sheet FY2025.current_liabilities", log)
        materiality = [f for f in result.forensic_findings
                       if f.metric == "normalization_adjustments_pct_of_operating_income"]
        self.assertEqual(len(materiality), 1)

    def test_a_one_off_whose_amount_the_cited_table_does_not_print_is_rejected(self):
        result, _, _ = _run(_reply(normalization_adjustments=[{**CREDITS, "amount": 2500.0}]))

        fy25 = result.earnings_quality[-1]
        self.assertEqual(fy25.adjustments, [])
        self.assertEqual(fy25.normalized_operating_income, 4355.0)
        self.assertIn("Rejected normalization FY2025 'Automotive regulatory credits': 2,500.00 is not printed in the "
                      "cited table tsla-is.", result.data_quality.reconciliation_log)

    def test_a_one_off_cited_from_a_footnote_table_is_accepted(self):
        restructuring = {"fiscal_year": 2025, "label": "Restructuring and other", "amount": 684.0,
                         "direction": "depressed_reported_earnings", "source_chunk_id": "tsla-restructuring"}
        result, judge, _ = _run(_reply(normalization_adjustments=[restructuring]), footnotes=[RESTRUCTURING_NOTE])

        self.assertEqual(result.earnings_quality[-1].normalized_operating_income, 4355.0 + 684.0)
        query = judge.call_args.args[0]
        self.assertIn("[FOOTNOTE TABLE: Restructuring] [chunk:tsla-restructuring]", query)
        self.assertIn("[STATEMENT TABLE: INCOME_STATEMENT] [chunk:tsla-is]", query)

    def test_the_judges_direction_and_place_of_a_one_off_are_not_used(self):
        for said in ({"direction": "depressed_reported_earnings", "affects": "net_income"}, {"direction": "up", "affects": "sales"}):
            result, _, _ = _run(_reply(normalization_adjustments=[{**CREDITS, **said}]))
            year = result.earnings_quality[-1]
            self.assertEqual((year.adjustments[0].direction, year.adjustments[0].affects),
                             ("inflated_reported_earnings", "operating_income"), said)
            self.assertEqual(year.normalized_operating_income, 2362.0)
            self.assertIn("— It raised profit by the filing's tag; place from the filing's own totals.",
                          " ".join(result.data_quality.reconciliation_log))

    def test_without_readable_tags_a_row_that_does_not_say_its_direction_is_rejected(self):
        def unreadable():
            raise RuntimeError("no connection")
        for tree in (unreadable, lambda: None):
            result, _, writer = _run(_reply(normalization_adjustments=[CREDITS]), tree=tree)
            self.assertEqual(result.earnings_quality[-1].normalized_operating_income, 4355.0)
            self.assertIn("Rejected normalization FY2025 'Automotive regulatory credits': neither its tag nor its row says",
                          writer.call_args.args[0])

    def test_a_one_off_of_unknown_place_leaves_the_margin_alone_and_says_so(self):
        note = {**RESTRUCTURING_NOTE, "table_markdown": "| Loss on sale of a business | 684 |"}
        sale = {"fiscal_year": 2025, "label": "Loss on sale of a business", "amount": 684.0,
                "direction": "depressed_reported_earnings", "source_chunk_id": "tsla-restructuring"}
        before = _run()[0].earnings_quality[-1]
        result, _, _ = _run(_reply(normalization_adjustments=[sale]), footnotes=[note])
        after = result.earnings_quality[-1]
        self.assertEqual(after.normalized_operating_margin_pct, before.normalized_operating_margin_pct)
        self.assertTrue(before.normalized_net_income < after.normalized_net_income < before.normalized_net_income + 684.0)
        self.assertIn("its place could not be confirmed, so the operating margin stays as reported",
                      " ".join(result.data_quality.reconciliation_log))

    def test_malformed_proposals_are_counted_and_unshown_citations_dropped(self):
        result, _, _ = _run(_reply(
            normalization_adjustments=[{"label": "no year"}],
            citations=[{"chunk_id": "tsla-is"}, {"chunk_id": "invented"}],
        ))
        self.assertIn("1 malformed correction / adjustment proposal(s) discarded.", result.data_quality.reconciliation_log)
        self.assertNotIn("invented", {c["chunk_id"] for c in result.citations})


def write_down_tree():
    """A write-down in each of two years, tagged in a table that the judge is not shown."""
    amounts = {"2025-12-31": 400.0, "2024-12-31": 900.0}
    role, name = "http://exco.com/role/income", "AssetImpairmentCharges"
    facts = [TreeFact(name, value * 1e6, f"{end[:4]}-01-01", end, {}, "iso4217:USD", -6, False, f"{value:,.0f}", "hidden-note",
                      "Plant write-down", "") for end, value in amounts.items()]
    facts.append(TreeFact("OperatingIncomeLoss", 4355e6, "2025-01-01", "2025-12-31", {}, "iso4217:USD", -6, False, "4,355", "tsla-is",
                          "Income from operations", ""))
    arcs = [TreeArc("presentation", role, "Income", "OperatingIncomeLoss", 1, None, None),
            TreeArc("calculation", role, "OperatingIncomeLoss", name, 1.0, -1.0, None)]
    return build_tree(facts, arcs, [StatementChunk("tsla-is", "income_statement", "", 10)], "2025-12-31",
                      texts={"hidden-note": "| Plant write-down | 400 | 900 |"})


class TestListedOneOffs(unittest.TestCase):
    def answer(self, *years):
        return _reply(one_off_answers=[{"id": "c1", "reason": "One plant closed.", "one_off_years": list(years)}])

    def test_the_judge_is_asked_about_every_year_side_by_side(self):
        _, judge, _ = _run(tree=write_down_tree)
        self.assertRegex(judge.call_args.args[0], r"c1 \| Plant write-down \| tag: asset impairment charges \| FY2025 400\.0 \(9% of profit\) \| "
                                                  r"FY2024 900\.0 \(\d+% of profit\)")
        self.assertTrue(judge.call_args.kwargs["listed"])

    def test_an_answer_for_an_older_year_changes_that_years_margin_only(self):
        before = _run()[0].earnings_quality
        after = _run(self.answer(2024), tree=write_down_tree)[0].earnings_quality
        gained = {new.fiscal_year: new.normalized_operating_income - old.normalized_operating_income for new, old in zip(after, before)}
        self.assertEqual({year: gain for year, gain in gained.items() if gain}, {2024: 900.0})
        item = next(year for year in after if year.fiscal_year == 2024).adjustments[0]
        self.assertEqual((item.amount, item.direction, item.affects, item.source_chunk_id),
                         (900.0, "depressed_reported_earnings", "operating_income", "hidden-note"))

    def test_a_listed_amount_without_an_answer_stays_and_is_told(self):
        result, _, _ = _run(tree=write_down_tree)
        self.assertEqual(result.earnings_quality[-1].adjustments, [])
        self.assertIn("1 possible one-off(s) were not judged and stay in earnings.", result.data_quality.reconciliation_log)

    def test_without_tags_the_judge_searches_by_itself(self):
        _, judge, _ = _run(tree=lambda: None)
        self.assertNotIn("ONE-OFF CANDIDATES", judge.call_args.args[0])
        self.assertFalse(judge.call_args.kwargs["listed"])

    def test_the_system_prompt_asks_for_answers_only_when_there_is_a_list(self):
        agent = FinancialAuditorAgent()
        self.assertIn("one_off_answers", agent.get_system_prompt(listed=True))
        self.assertNotIn("one_off_answers", agent.get_system_prompt())
        self.assertIn("Identify NON-RECURRING or NON-CORE items", agent.get_system_prompt())


class TestJudgeEvidence(unittest.TestCase):
    def test_the_footnote_search_skips_the_statement_tables(self):
        with patch(TAGGED, return_value=NO_TAGGED_FILING), \
                patch(FETCH, return_value=tsla_payloads()), \
                patch(FOOTNOTES, return_value=[]) as footnotes, \
                patch(DEBT_NOTES, return_value=[]), \
                patch(SUPPORTING, return_value=[]), \
                patch.object(FinancialAuditorAgent, "_run_judgement_llm", return_value=_reply()):
            FinancialAuditorAgent().audit(ticker="TSLA", fiscal_year=2025)
        self.assertEqual(footnotes.call_args.args, ("TSLA", 2025, {"tsla-is", "tsla-bs", "tsla-cf"}))

    def test_without_footnotes_the_judge_is_told_so(self):
        _, judge, _ = _run()
        self.assertIn("No footnote tables on one-off items were found", judge.call_args.args[0])


class TestUnreadableStatements(unittest.TestCase):
    def test_without_two_years_of_revenue_the_audit_fails_with_the_reason_before_any_llm_call(self):
        for tables, tagged, reason in (
            (_unnamed_revenue_tables(), NO_TAGGED_FILING, r"names: no revenue for both FY2024 and FY2025"),
            (_unparsable_tables(), NO_TAGGED_FILING, r"no income statement was found"),
            (_unparsable_tables(), _without(_tagged_tsla(), 2025, "revenue"), r"tagged: no revenue for both FY2024"),
        ):
            with self.subTest(reason=reason), patch(COMPLETE) as complete:
                with self.assertRaisesRegex(ValueError, reason):
                    _run(tables=tables, tagged=tagged)
                complete.assert_not_called()

    def test_a_balance_sheet_that_does_not_balance_is_named_as_the_reason(self):
        tables = tsla_payloads()
        for table in tables["balance_sheet"]:
            table["table_markdown"] = re.sub(r"(\| Total assets \|[^\n]*?)137,806", r"\g<1>187,806", table["table_markdown"])
        with self.assertRaisesRegex(ValueError, "names: failed check FY2025 balance sheet: total assets"):
            _run(tables=tables)

    def test_a_filing_without_tags_keeps_its_audit_when_one_line_cannot_be_read(self):
        full, _, _ = _run()
        tables = tsla_payloads()
        tables["cash_flow"] = []
        result, _, _ = _run(tables=tables)
        latest = result.multi_year_history[-1]
        self.assertEqual(result.data_quality.extractor, "names")
        self.assertEqual((latest.operating_cash_flow, latest.free_cash_flow), (None, None))
        self.assertEqual(latest.operating_income, full.multi_year_history[-1].operating_income)
        self.assertEqual(result.balance_sheet, full.balance_sheet)
        self.assertLessEqual({"unread_operating_cash_flow", "unread_capital_expenditures"},
                             {f.metric for f in result.forensic_findings})

    def test_no_statement_tables_fail_the_audit_before_any_llm_call(self):
        with self.assertRaisesRegex(ValueError, "No Item 8 statement tables"):
            _run(tables={})


class TestExtractorChoice(unittest.TestCase):
    def test_the_tagged_extraction_is_the_audit_input_when_the_filing_has_tagged_facts(self):
        with patch(NAMES) as names:
            result, _, _ = _run(tagged=_tagged_tsla())

        names.assert_not_called()
        self.assertEqual(result.data_quality.extractor, "tagged")
        self.assertEqual(result.data_quality.extraction_mode, "deterministic")
        self.assertEqual(result.balance_sheet.net_debt, -35683.0)

    def test_the_tagged_extraction_runs_all_six_layers_over_the_audit_window(self):
        with patch(TAGGED, return_value=NO_TAGGED_FILING) as tagged:
            FinancialAuditorAgent._extract_tagged("TSLA", 2025, [2023, 2024, 2025])
        self.assertEqual(tagged.call_args.args, ("TSLA", 2025, [2023, 2024, 2025]))
        self.assertEqual(tagged.call_args.kwargs, {"layers": TAGGED_LAYERS})
        self.assertEqual(TAGGED_LAYERS, 6)

    def test_without_tagged_facts_the_names_extractor_reads_the_filing(self):
        result, _, _ = _run()
        self.assertEqual(result.data_quality.extractor, "names")
        self.assertEqual(result.balance_sheet.net_debt, -35683.0)

    def test_a_window_read_only_from_older_filings_is_not_used(self):
        result, _, _ = _run(tagged=_tagged_tsla(filing_year=2024))
        self.assertEqual(result.data_quality.extractor, "names")

    def test_a_failed_tagged_extraction_falls_back_to_the_names_extractor(self):
        result, _, _ = _run(tagged=RuntimeError("database unavailable"))
        self.assertEqual(result.data_quality.extractor, "names")

    def test_an_unusable_tagged_extraction_falls_back_to_the_names_extractor(self):
        unusable = _tagged_tsla()
        unusable.years = []  # e.g. the tagged window is empty
        result, _, _ = _run(tagged=unusable)
        self.assertEqual(result.data_quality.extractor, "names")
        self.assertEqual(result.data_quality.extraction_mode, "deterministic")

    def test_one_unread_line_is_a_named_gap_and_the_rest_of_the_audit_stands(self):
        full, _, _ = _run(tagged=_tagged_tsla())
        tagged = _without(_tagged_tsla(), 2025, "operating_income")
        result, _, _ = _run(tagged=tagged, tables=_unparsable_tables())

        self.assertEqual((result.data_quality.extraction_mode, result.data_quality.extractor), ("deterministic", "tagged"))
        latest, expected = result.multi_year_history[-1], full.multi_year_history[-1]
        self.assertIsNone(latest.operating_income)
        for line in ("revenue", "net_income", "operating_cash_flow", "free_cash_flow"):
            self.assertEqual(getattr(latest, line), getattr(expected, line))
        self.assertEqual(result.balance_sheet, full.balance_sheet)
        self.assertIn("FY2025.operating_income", result.data_quality.missing_fields)
        finding = next(f for f in result.forensic_findings if f.metric == "unread_operating_income")
        self.assertEqual(finding.message, "DATA QUALITY: FY2025 operating income could not be read or confirmed from the "
                         "filing (low confidence); every figure that needs it is shown as not available.")

    def test_no_cash_flow_line_and_no_share_count_still_give_an_audit(self):
        tagged = _without(_tagged_tsla(), 2025, "operating_cash_flow", "weighted_diluted_shares",
                          "period_end_shares_outstanding")
        result, _, _ = _run(tagged=tagged, tables=_unparsable_tables())
        self.assertEqual((result.multi_year_history[-1].free_cash_flow, result.balance_sheet.valuation_shares_outstanding),
                         (None, None))
        self.assertIsNotNone(result.multi_year_history[-1].operating_income)
        self.assertEqual({f.metric for f in result.forensic_findings if f.metric.startswith("unread_")},
                         {"unread_operating_cash_flow", "unread_share_count"})

    def test_no_profit_line_and_no_balance_sheet_still_give_a_partial_audit(self):
        tagged = _without(_tagged_tsla(), 2025, "operating_income", "net_income")
        tagged = _without(tagged, 2025, *list(tagged.balance[2025]))
        result, _, _ = _run(tagged=tagged, tables=_unparsable_tables())
        self.assertIsNotNone(result.multi_year_history[-1].free_cash_flow)
        self.assertEqual((result.balance_sheet.total_liquid_cash, result.balance_sheet.net_debt), (None, None))
        self.assertEqual(result.profitability_and_return_ratios.equity_status, "unknown_book_equity")

    def test_a_complete_names_result_is_preferred_over_gaps(self):
        result, _, _ = _run(tagged=_without(_tagged_tsla(), 2025, "operating_income"))
        self.assertEqual(result.data_quality.extractor, "names")
        self.assertIsNotNone(result.multi_year_history[-1].operating_income)

    def test_an_invalid_value_becomes_a_gap_and_does_not_reject_the_audit(self):
        tagged = _tagged_tsla()
        for values, name in ((tagged.annual, "diluted_weighted_shares"), (tagged.balance, "weighted_diluted_shares")):
            values[2025][name] *= 1_000_000
        result, _, _ = _run(tagged=tagged)
        self.assertEqual(result.data_quality.extractor, "tagged")
        self.assertIsNone(result.balance_sheet.weighted_diluted_shares)
        self.assertEqual(result.balance_sheet.share_count_source, "period_end_basic_only")
        entry = result.data_quality.field_provenance["FY2025.weighted_diluted_shares"]
        self.assertEqual(entry["status"], "gap: invalid value")
        self.assertIn("thousands or raw units", entry["reason"])

    def test_the_judge_cannot_fill_a_gap(self):
        tables = _unparsable_tables()
        cited = tables["balance_sheet"][0]["chunk_id"]
        reply = _reply(corrections=[{"target": "annual", "fiscal_year": 2025, "field": "operating_income", "value": 0.0,
                                     "reason": "pre-tax profit", "source_chunk_id": cited}])
        result, _, _ = _run(reply, tables=tables, tagged=_without(_tagged_tsla(), 2025, "operating_income"))
        self.assertIsNone(result.multi_year_history[-1].operating_income)
        self.assertIn("a correction cannot fill it", " ".join(result.data_quality.reconciliation_log))


if __name__ == "__main__":
    unittest.main()
