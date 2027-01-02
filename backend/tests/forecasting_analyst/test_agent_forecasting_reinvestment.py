"""Forecasting Analyst wiring for the margin-evidence screen and the CapEx steady state (mocked judge, no network)."""

import json
import unittest
from typing import Any, Dict
from unittest.mock import patch

from app.agents.specialized.supervisor import DEFAULT_TERMINAL_GROWTH
from app.agents.specialized.forecasting_analyst import ForecastingAnalystAgent
from tests.forecast_fixtures import (
    AMZN_GUIDANCE_CHUNK,
    GUIDANCE_CHUNK,
    MARGIN_OUTLOOK_CHUNK,
    make_aapl_audit,
    make_chunk,
)

LOCATE = "app.agents.specialized.forecasting_analyst.context.locate_section_chunks"
CHUNKS = [make_chunk("c1", GUIDANCE_CHUNK), make_chunk("m1", MARGIN_OUTLOOK_CHUNK)]
REVERSAL = {"revenue_growth_pct": [6.0, 5.5, 5.0, 4.0, 3.0], "operating_margin_pct": [31.0, 29.0, 27.0, 26.0, 25.0]}


def _run(proposal: Dict[str, Any], chunks=CHUNKS):
    with patch(LOCATE, return_value=(chunks, "item_label")), \
            patch.object(ForecastingAnalystAgent, "_run_judgement_llm", return_value=json.dumps(proposal)), \
            patch.object(ForecastingAnalystAgent, "_run_write_llm", side_effect=RuntimeError("offline")):
        return ForecastingAnalystAgent().forecast(
            ticker="AAPL", fiscal_year=2025, financial_audit=make_aapl_audit(), terminal_growth=DEFAULT_TERMINAL_GROWTH,
        )


class TestForecasterMarginEvidence(unittest.TestCase):
    def test_uncited_margin_reversal_is_clamped(self):
        out = _run(REVERSAL)
        self.assertEqual(out.guidance_source, "mdna_informed")
        floor = round(out.assumptions.base_operating_margin * 100 - 1.0, 2)
        self.assertTrue(all(y.projected_ebit_margin_pct >= floor for y in out.forecast_schedule))
        self.assertTrue(any(a.driver == "operating_margin" and "expanding" in a.reason for a in out.driver_adjustments))

    def test_cited_margin_outlook_allows_reversal(self):
        out = _run({**REVERSAL, "margin_citation_chunk_id": "m1"})
        self.assertEqual([y.projected_ebit_margin_pct for y in out.forecast_schedule], [31.0, 29.0, 27.0, 26.0, 25.0])
        self.assertFalse(any(a.driver == "operating_margin" for a in out.driver_adjustments))

    def test_capex_guidance_chunk_is_not_margin_evidence(self):
        out = _run({**REVERSAL, "margin_citation_chunk_id": "c1"})
        self.assertTrue(any("citation 'c1'" in a.reason for a in out.driver_adjustments))

    def test_reinvestment_rationale_is_code_written_and_describes_the_fade(self):
        out = _run(REVERSAL)
        self.assertIn("steady state", out.reinvestment_rationale)
        self.assertIn("return on new capital", out.reinvestment_rationale)
        d = out.applied_drivers
        self.assertEqual(len(d.capex_path), out.forecast_horizon_years)
        self.assertEqual(d.capex_path[-1], d.steady_state_capex_pct_of_revenue)

    def test_amzn_style_guidance_does_not_trigger_the_llm(self):
        with patch(LOCATE, return_value=([make_chunk("a1", AMZN_GUIDANCE_CHUNK)], "item_label")), \
                patch.object(ForecastingAnalystAgent, "_run_judgement_llm") as judge:
            out = ForecastingAnalystAgent().forecast(ticker="AMZN", fiscal_year=2025, financial_audit=make_aapl_audit(), terminal_growth=DEFAULT_TERMINAL_GROWTH)
        judge.assert_not_called()
        self.assertEqual(out.guidance_source, "historical_fade")


if __name__ == "__main__":
    unittest.main()
