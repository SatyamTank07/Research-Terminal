"""The write step: the auditor summary is written over the final audit and checked against its figures."""

import json
import unittest

from app.agents.specialized.financial_auditor.agent_financial_auditor import build_audit_from_inputs
from app.agents.specialized.financial_auditor.context import build_statement_grids, extract_audit_inputs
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
    return render_write_prompt(ticker="tsla", fiscal_year=2025, extraction_mode="deterministic", audit=_tsla_audit(),
                               reconciliation_log=list(log), restatement_notes=["FY2024 revenue was reclassified."])


class TestRenderWritePrompt(unittest.TestCase):
    def test_shows_the_final_audit_the_log_and_the_restatement_notes(self):
        prompt = _prompt()
        self.assertTrue(prompt.startswith("Write the auditor summary for the TSLA FY2025 audit from the final numbers"))
        self.assertIn("- Normalized FY2025 operating_income: removed 'Automotive regulatory credits'", prompt)
        self.assertIn("- FY2024 revenue was reclassified.", prompt)
        self.assertIn('"multi_year_history"', prompt)
        for label in SUMMARY_LABELS:
            self.assertIn(f"**{label}**", prompt)

    def test_an_empty_log_says_nothing_was_applied(self):
        self.assertIn("- No corrections or one-off adjustments.", _prompt(log=()))


class TestWriteAuditorSummary(unittest.TestCase):
    def test_sentences_with_figures_absent_from_the_final_audit_are_removed(self):
        reply = json.dumps({"auditor_summary": "**Earnings Quality** Net income was $3,794M. Margins hit 61.7%."})
        self.assertEqual(write_auditor_summary(_prompt(), lambda p: reply), "**Earnings Quality** Net income was $3,794M.")

    def test_an_empty_or_failed_reply_gives_none(self):
        self.assertIsNone(write_auditor_summary(_prompt(), lambda p: "{}"))

        def fail(prompt):
            raise RuntimeError("timeout")
        self.assertIsNone(write_auditor_summary(_prompt(), fail))


class TestCodeSummary(unittest.TestCase):
    def test_five_labelled_paragraphs_from_the_final_figures(self):
        summary = code_summary(_tsla_audit())
        paragraphs = summary.split("\n\n")
        self.assertEqual([p.split("**")[1] for p in paragraphs], list(SUMMARY_LABELS))
        self.assertIn("net income $3,794M", summary)
        self.assertIn("net cash position of $35,683M", summary)
        self.assertIn("SHARE_DILUTION", paragraphs[-1])

    def test_every_code_figure_passes_the_figure_check(self):
        audit = _tsla_audit()
        prompt = render_write_prompt(ticker="TSLA", fiscal_year=2025, extraction_mode="deterministic", audit=audit,
                                     reconciliation_log=[], restatement_notes=[])
        summary = code_summary(audit)
        self.assertEqual(write_auditor_summary(prompt, lambda p: json.dumps({"auditor_summary": summary})), summary)


if __name__ == "__main__":
    unittest.main()
