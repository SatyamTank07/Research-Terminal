"""The write step: the auditor summary is written over the final audit and checked against its figures."""

import json
import unittest

from app.agents.specialized.financial_auditor.agent_financial_auditor import build_audit_from_inputs
from app.agents.specialized.financial_auditor.context import build_statement_grids, extract_audit_inputs
from app.agents.specialized.financial_auditor.facts import audit_facts
from app.agents.specialized.financial_auditor.write import (
    SUMMARY_LABELS,
    code_summary,
    render_write_prompt,
    write_auditor_summary,
)
from tests.statement_fixtures import tsla_payloads


def _tsla_audit():
    inputs = extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025]).to_tool_kwargs()
    return build_audit_from_inputs(inputs)


def _prompt(log=("Normalized FY2025 operating_income: removed 'Automotive regulatory credits' (1,993.0M)",)):
    audit = _tsla_audit()
    return render_write_prompt(ticker="tsla", fiscal_year=2025, audit=audit,
                               facts=audit_facts(audit), reconciliation_log=list(log),
                               restatement_notes=["FY2024 revenue was reclassified."])


class TestRenderWritePrompt(unittest.TestCase):
    def test_shows_the_facts_the_log_and_the_restatement_notes(self):
        prompt = _prompt()
        self.assertTrue(prompt.startswith("Write the auditor summary for the TSLA FY2025 audit from the final numbers"))
        self.assertIn("- Normalized FY2025 operating_income: removed 'Automotive regulatory credits'", prompt)
        self.assertIn("- FY2024 revenue was reclassified.", prompt)
        self.assertIn("{net_income_FY2025}: Net income, FY2025 = $3.8B", prompt)
        self.assertIn('"code": "SHARE_DILUTION"', prompt)
        self.assertNotIn('"multi_year_history"', prompt)  # raw numbers are not shown, only slots
        for label in SUMMARY_LABELS:
            self.assertIn(f"**{label}**", prompt)

    def test_an_empty_log_says_nothing_was_applied(self):
        self.assertIn("- No corrections or one-off adjustments.", _prompt(log=()))


class TestWriteAuditorSummary(unittest.TestCase):
    def setUp(self):
        self.facts = audit_facts(_tsla_audit())

    def _write(self, summary):
        return write_auditor_summary(_prompt(), self.facts, lambda p: json.dumps({"auditor_summary": summary}))

    def test_slots_fill_from_the_final_audit(self):
        result = self._write("**Balance Sheet & Returns** Net cash was {net_cash_FY2025} and the current ratio "
                             "{current_ratio_FY2025}; operating margin moved {operating_margin_change_FY2025}.")
        self.assertEqual(result.text, "**Balance Sheet & Returns** Net cash was $35.7B and the current ratio 2.2x; "
                                      "operating margin moved -265 bps.")

    def test_a_typed_figure_drops_its_sentence_even_when_it_is_right(self):
        with self.assertNoLogs("finance_agent.agents.financial_auditor", "WARNING"):
            result = self._write("**Earnings Quality** Net income was {net_income_FY2025}. Net income was $3,794M.")
        self.assertEqual(result.text, "**Earnings Quality** Net income was $3.8B.")
        self.assertEqual(result.dropped, 1)

    def test_a_slot_for_an_unknown_figure_drops_its_sentence(self):
        audit = _tsla_audit()
        audit["balance_sheet"] = {**audit["balance_sheet"], "total_debt": None, "net_debt": None,
                                  "net_cash_position": None, "unreadable_debt": ["long_term_debt"]}
        facts = audit_facts(audit)
        self.assertNotIn("net_cash_FY2025", facts)
        self.assertNotIn("net_debt_FY2025", facts)
        self.assertNotIn("total_debt_FY2025", facts)
        reply = json.dumps({"auditor_summary": "**Balance Sheet & Returns** Liquid cash was {liquid_cash_FY2025}. "
                                               "Net cash was {net_cash_FY2025}."})
        result = write_auditor_summary(_prompt(), facts, lambda p: reply)
        self.assertEqual(result.text, "**Balance Sheet & Returns** Liquid cash was $44.1B.")

    def test_sentences_with_copied_values_get_one_repair_call(self):
        replies = iter([
            json.dumps({"auditor_summary": "**Earnings Quality** Net income was $3.8B. Accruals were negative."}),
            json.dumps({"rewrites": ["**Earnings Quality** Net income was {net_income_FY2025}."]}),
        ])
        prompts = []

        def complete(prompt):
            prompts.append(prompt)
            return next(replies)
        result = write_auditor_summary(_prompt(), self.facts, complete)
        self.assertEqual(len(prompts), 2)
        self.assertIn("1. **Earnings Quality** Net income was $3.8B.", prompts[1])
        self.assertEqual(result.text, "**Earnings Quality** Net income was $3.8B. Accruals were negative.")
        self.assertEqual(result.template, "**Earnings Quality** Net income was {net_income_FY2025}. Accruals were negative.")

    def test_the_prompt_shows_a_worked_slot_example(self):
        self.assertIn("NEVER copy them into the text", _prompt())
        self.assertIn("{operating_income_FY2025}", _prompt())

    def test_a_reply_that_loses_every_sentence_has_no_text_but_is_still_counted(self):
        result = self._write("Margins hit 61.7%.")
        self.assertEqual((result.text, result.template), ("", ""))
        self.assertEqual((result.counts.sentences, result.counts.invented_figures, result.counts.lost), (1, 1, 1))

    def test_an_empty_or_failed_reply_gives_none(self):
        self.assertIsNone(write_auditor_summary(_prompt(), self.facts, lambda p: "{}"))

        def fail(prompt):
            raise RuntimeError("timeout")
        self.assertIsNone(write_auditor_summary(_prompt(), self.facts, fail))


class TestAuditFactSources(unittest.TestCase):
    def test_each_line_cites_its_own_audit_field_and_year_and_a_change_cites_nothing(self):
        facts = audit_facts(_tsla_audit())
        self.assertEqual(facts.get("revenue_FY2024").source, ("field", "revenue", 2024))
        self.assertEqual(facts.get("liquid_cash_FY2025").source, ("field", "total_liquid_cash", 2025))
        self.assertEqual(facts.get("net_cash_FY2025").source, ("field", "net_debt", 2025))
        self.assertIsNone(facts.get("revenue_change_FY2025").source)


class TestCodeSummary(unittest.TestCase):
    def test_five_labelled_paragraphs_from_the_final_figures(self):
        summary = code_summary(_tsla_audit())
        paragraphs = summary.split("\n\n")
        self.assertEqual([p.split("**")[1] for p in paragraphs], list(SUMMARY_LABELS))
        self.assertIn("net income $3.8B", summary)
        self.assertIn("net cash position of $35.7B", summary)
        self.assertIn("SHARE_DILUTION", paragraphs[-1])


if __name__ == "__main__":
    unittest.main()
