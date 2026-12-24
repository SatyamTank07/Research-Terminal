"""The counts of a finished run: one entry per agent that ran, nothing for one that did not."""

import unittest

from app.agents.pipeline.grounding import RunGrounding, count_grounding
from app.agents.shared.prose_counts import ProseCounts
from tests.lead_synthesizer.report_fixtures import mock_audit, mock_dcf, mock_moat, mock_risk


def _report(**fields):
    base = {"prose_counts": ProseCounts(sentences=9, invented_figures=1, lost=1), "sources": ["s1", "s2"], "dead_citations": 0}
    return type("Report", (), {**base, **fields})()


class TestCountGrounding(unittest.TestCase):
    def test_each_agent_that_ran_has_its_own_entry(self):
        moat, risk = mock_moat(), mock_risk()
        moat.data_quality.claims_proposed, moat.data_quality.claims_dropped = 8, 5
        moat.data_quality.quotes_verified, moat.data_quality.quotes_off_topic, moat.data_quality.quotes_rejected = 3, 4, 1
        risk.data_quality.risks_proposed, risk.data_quality.quotes_verified, risk.data_quality.quotes_rejected = 6, 7, 2
        audit = mock_audit().model_copy(update={"prose_counts": ProseCounts(sentences=10, unknown_slots=2, lost=2)})
        run = count_grounding({"business_moat": moat, "risk_audit": risk, "financial_audit": audit}, _report())
        self.assertEqual((run.evidence["strategist"].claims_dropped, run.evidence["strategist"].quotes), (5, 8))
        self.assertEqual((run.evidence["risk"].claims, run.evidence["risk"].quotes_not_in_filing), (6, 2))
        self.assertEqual({name: counts.invented for name, counts in run.prose.items()}, {"auditor": 2, "synthesizer": 1})
        self.assertEqual((run.citations, run.dead_citations), (2, 0))

    def test_an_agent_that_did_not_run_or_wrote_nothing_is_left_out_not_zero(self):
        run = count_grounding({"business_moat": None, "dcf_valuation": mock_dcf()},
                              _report(prose_counts=None, sources=[], dead_citations=None))
        self.assertEqual((run.evidence, run.prose, run.dead_citations), ({}, {}, None))

    def test_the_counts_survive_json(self):
        run = count_grounding({}, _report())
        self.assertEqual(RunGrounding.model_validate_json(run.model_dump_json()), run)


if __name__ == "__main__":
    unittest.main()
