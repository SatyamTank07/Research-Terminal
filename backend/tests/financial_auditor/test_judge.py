"""What the judge is asked, and reading its reply: corrections, one-off adjustments, restatement notes and citations."""

import unittest
from dataclasses import replace

from app.agents.specialized.financial_auditor.context import ExtractionResult
from app.agents.specialized.financial_auditor.judge import (
    JudgeEvidence,
    _describe_candidate,
    read_audit_proposal,
    render_judge_prompt,
)
from app.agents.specialized.financial_auditor.modules.earnings_normalization import OneOffCandidate
from app.agents.specialized.financial_auditor.modules.earnings_normalization.candidates import CandidateYear
from app.agents.specialized.financial_auditor.modules.statement_integrity import assess_statement_integrity

ADJUSTMENT = {"fiscal_year": 2025, "label": "Automotive regulatory credits", "amount": 1993.0,
              "direction": "inflated_reported_earnings", "source_chunk_id": "credits"}
CORRECTION = {"target": "balance_sheet", "fiscal_year": 2025, "field": "current_liabilities", "value": 31714.0,
              "reason": "Balance sheet row", "source_chunk_id": "bs"}


class TestJudgePrompt(unittest.TestCase):
    def test_the_question_does_not_change_with_the_findings_or_what_only_they_read(self):
        def prompt(findings, **bought):
            inputs = {"annual_financials": [{"fiscal_year": 2025, "revenue": 100.0, **bought}]}
            extraction = ExtractionResult(fiscal_year=2025)
            return render_judge_prompt(
                ticker="X", fiscal_year=2025, audit_years=[2025], available_fiscal_years=None, inputs=inputs,
                baseline={"multi_year_history": [{"revenue": 100.0}], "forensic_findings": findings}, extraction=extraction,
                integrity=assess_statement_integrity(extraction), evidence=JudgeEvidence()), inputs

        plain, _ = prompt([])
        warned, inputs = prompt([{"code": "HIGH_ACCRUALS"}], bought_receivables=7.0, bought_inventories=8.0)
        self.assertEqual(warned, plain)
        self.assertIn('"revenue": 100.0', plain)
        self.assertEqual(inputs["annual_financials"][0]["bought_receivables"], 7.0)  # the audit's own inputs keep them


class TestReadAuditProposal(unittest.TestCase):
    def test_reads_every_proposal_kind(self):
        proposal = read_audit_proposal({
            "corrections": [CORRECTION],
            "normalization_adjustments": [ADJUSTMENT],
            "restatement_notes": ["FY2024 revenue was reclassified.", "  "],
            "citations": [{"chunk_id": "bs"}, {"item": "Item 8"}],
        })
        self.assertEqual([c.field for c in proposal.corrections], ["current_liabilities"])
        self.assertEqual([a.amount for a in proposal.adjustments], [1993.0])
        self.assertEqual(proposal.restatement_notes, ["FY2024 revenue was reclassified."])
        self.assertEqual(proposal.citations, [{"chunk_id": "bs"}])
        self.assertEqual(proposal.malformed, 0)

    def test_an_empty_reply_proposes_nothing(self):
        proposal = read_audit_proposal({})
        self.assertEqual((proposal.corrections, proposal.adjustments, proposal.restatement_notes), ([], [], []))

    def test_malformed_items_are_dropped_and_counted(self):
        proposal = read_audit_proposal({
            "corrections": [CORRECTION, {"target": "cash_flow", "fiscal_year": 2025}],
            "normalization_adjustments": [ADJUSTMENT, {**ADJUSTMENT, "amount": -5.0}, "not a dict"],
        })
        self.assertEqual((len(proposal.corrections), len(proposal.adjustments)), (1, 1))
        self.assertEqual(proposal.malformed, 3)

    def test_an_unreadable_direction_or_place_does_not_cost_the_one_off(self):
        proposal = read_audit_proposal({"normalization_adjustments": [
            {**ADJUSTMENT, "direction": "up", "affects": "sales", "basis": "made up"},
            {name: value for name, value in ADJUSTMENT.items() if name != "direction"}]})
        self.assertEqual((len(proposal.adjustments), proposal.malformed), (2, 0))
        self.assertIsNone(proposal.adjustments[0].basis)

    def test_a_non_list_field_reads_as_none(self):
        proposal = read_audit_proposal({"corrections": "none", "restatement_notes": "none"})
        self.assertEqual((proposal.corrections, proposal.restatement_notes, proposal.malformed), ([], [], 0))


def row(row_id, part_of=None, **years):
    return OneOffCandidate(row_id, f"Row {row_id}", "tag", {int(year[2:]): CandidateYear(amount, f"table-{row_id}")
                                                           for year, amount in years.items()}, part_of)


class TestAnswersToTheList(unittest.TestCase):
    ROWS = (row("c1", FY2025=100.0, FY2024=90.0), row("c2", "c1", FY2025=60.0, FY2024=70.0), row("c3", "c2", FY2025=10.0))

    def read(self, *answers, **more):
        proposal = read_audit_proposal({"one_off_answers": [{"id": name, "reason": "why", "one_off_years": years}
                                                            for name, years in answers], **more}, self.ROWS)
        return [(item.label, item.fiscal_year, item.amount) for item in proposal.adjustments], proposal

    def test_amount_year_and_source_come_from_the_list(self):
        taken, proposal = self.read(("c1", [2024]), ("c2", []), ("c3", []))
        self.assertEqual(taken, [("Row c1", 2024, 90.0)])
        item = proposal.adjustments[0]
        self.assertEqual((item.source_chunk_id, item.rationale, item.listed), ("table-c1", "why", True))
        self.assertEqual((proposal.malformed, proposal.unanswered), (0, 0))

    def test_an_amount_and_the_row_that_holds_it_are_not_both_taken_out_of_one_year(self):
        taken, _ = self.read(("c1", [2025]), ("c2", [2025, 2024]), ("c3", [2025]))
        self.assertEqual(taken, [("Row c1", 2025, 100.0), ("Row c2", 2024, 70.0)])

    def test_a_row_that_only_may_hold_the_amount_counts_too(self):
        rows = (row("c1", FY2025=100.0), row("c2", FY2025=80.0), replace(row("c3", "c2", FY2025=30.0), may_be_in=("c2", "c1")))
        for taken_too in ("c1", "c2"):
            answers = [{"id": name, "one_off_years": [2025]} for name in (taken_too, "c3")]
            taken = read_audit_proposal({"one_off_answers": answers}, rows).adjustments
            self.assertEqual([item.label for item in taken], [f"Row {taken_too}"])

    def test_a_net_row_gives_way_to_a_larger_event_it_offsets_in_that_year_only(self):
        rows = (replace(row("c1", FY2025=70.0, FY2024=90.0), nets=("c2",)), row("c2", FY2025=190.0, FY2024=20.0),
                row("c3", "c1", FY2025=30.0))
        answers = [{"id": "c1", "one_off_years": [2025, 2024]}, {"id": "c2", "one_off_years": [2025]}, {"id": "c3", "one_off_years": [2025]}]
        taken = read_audit_proposal({"one_off_answers": answers}, rows).adjustments
        self.assertEqual([(item.label, item.fiscal_year) for item in taken], [("Row c1", 2024), ("Row c2", 2025), ("Row c3", 2025)])

    def test_what_cannot_be_read_is_counted_and_costs_no_other_answer(self):
        taken, proposal = self.read(("c1", [2025, 2019]), ("c9", [2025]), ("c3", "2025"))
        self.assertEqual(taken, [("Row c1", 2025, 100.0)])
        self.assertEqual((proposal.malformed, proposal.malformed_adjustments, proposal.unanswered), (3, 3, 2))
        self.assertEqual(read_audit_proposal({"one_off_answers": {"c1": []}}, self.ROWS).malformed, 1)

    def test_a_proposal_cannot_overrule_the_answer_to_a_listed_amount(self):
        taken, _ = self.read(("c1", []), normalization_adjustments=[{**ADJUSTMENT, "amount": 100.0}, ADJUSTMENT])
        self.assertEqual(taken, [(ADJUSTMENT["label"], 2025, 1993.0)])

    def test_the_filings_own_words_stand_under_the_row(self):
        told = _describe_candidate(replace(self.ROWS[0], notes=("$90 million related to one brand.",)), {2025: 1000.0, 2024: 900.0})
        self.assertEqual(told, "c1 | Row c1 | tag: tag | FY2025 100.0 (10% of profit) | FY2024 90.0 (10% of profit)\n"
                               "    note: $90 million related to one brand.")

    def test_without_a_list_answers_are_not_read(self):
        self.assertEqual(read_audit_proposal({"one_off_answers": [{"id": "c1", "one_off_years": [2025]}]}).adjustments, [])


if __name__ == "__main__":
    unittest.main()
