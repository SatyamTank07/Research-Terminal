"""Reading the judge's reply: corrections, one-off adjustments, restatement notes and citations."""

import unittest

from app.agents.specialized.financial_auditor.judge import read_audit_proposal

ADJUSTMENT = {"fiscal_year": 2025, "label": "Automotive regulatory credits", "amount": 1993.0,
              "direction": "inflated_reported_earnings", "source_chunk_id": "credits"}
CORRECTION = {"target": "balance_sheet", "fiscal_year": 2025, "field": "current_liabilities", "value": 31714.0,
              "reason": "Balance sheet row", "source_chunk_id": "bs"}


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


if __name__ == "__main__":
    unittest.main()
