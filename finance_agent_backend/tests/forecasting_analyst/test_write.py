"""Tests for the forecast write step: the rationale describes only the screened drivers (no LLM, no network)."""

import json
import unittest

from app.agents.specialized.forecasting_analyst.agent_forecasting_analyst import build_forecast
from app.agents.specialized.forecasting_analyst.modules.audited_baseline import build_forecast_baseline
from app.agents.specialized.forecasting_analyst.modules.management_guidance import assess_mdna_guidance
from app.agents.specialized.forecasting_analyst.modules.revenue_and_margin_drivers import (
    ForecastDriverProposal,
    screen_forecast_drivers,
)
from app.agents.specialized.forecasting_analyst.write import render_write_prompt, write_driver_rationales
from app.agents.specialized.supervisor import DEFAULT_TERMINAL_GROWTH
from tests.forecast_fixtures import GUIDANCE_CHUNK, HISTORY_CHUNK, make_aapl_audit, make_chunk

CHUNKS = [make_chunk("c1", GUIDANCE_CHUNK), make_chunk("c2", HISTORY_CHUNK)]


def _prompt(**proposal):
    baseline = build_forecast_baseline(make_aapl_audit())
    screen = screen_forecast_drivers(
        ForecastDriverProposal(**{
            "revenue_growth_pct": [7.0, 6.5, 6.0, 5.0, 4.0], "operating_margin_pct": [32.0, 32.5, 33.0, 33.0, 33.0],
            "evidence_chunk_ids": ["c1", "c1"], **proposal,
        }),
        baseline, {"c1", "c2"}, DEFAULT_TERMINAL_GROWTH,
    )
    prompt, _ = render_write_prompt(
        ticker="AAPL", fiscal_year=2025, baseline=baseline,
        build=build_forecast(baseline, screen.drivers, DEFAULT_TERMINAL_GROWTH), screen=screen,
        mdna=assess_mdna_guidance(CHUNKS), chunks=CHUNKS, terminal_growth=DEFAULT_TERMINAL_GROWTH,
    )
    return prompt


class TestRenderWritePrompt(unittest.TestCase):
    def test_shows_the_applied_path_and_only_the_cited_excerpts(self):
        prompt = _prompt()
        self.assertTrue(prompt.startswith("Write the growth and margin rationale for the AAPL FY2025 forecast."))
        self.assertIn("Y1 7.00%, Y2 6.50%", prompt)
        self.assertIn("Y3 33.00%", prompt)
        self.assertEqual(prompt.count("\n[c1] "), 1)
        self.assertNotIn("[c2]", prompt)

    def test_a_clamped_driver_shows_the_applied_value_not_the_proposal(self):
        prompt = _prompt(revenue_growth_pct=[40.0, 8.0, 7.0, 6.0, 5.0])
        self.assertIn("revenue_growth year 1 clamped to 21.43%", prompt)
        self.assertNotIn("40.00%", prompt)
        self.assertNotIn("40%", prompt)


class TestWriteDriverRationales(unittest.TestCase):
    def test_sentences_with_unscreened_figures_are_removed(self):
        prompt = _prompt(revenue_growth_pct=[40.0, 8.0, 7.0, 6.0, 5.0])
        reply = {
            "growth_rationale": "Growth starts at 21.43% and fades to 5.00%. Management targets 40% growth.",
            "margin_rationale": "Margins reach 33.00%.",
            "citations": [{"chunk_id": "c1"}, {"chunk_id": "c2"}, "c1"],
        }
        rationales, citations = write_driver_rationales(prompt, {"c1"}, lambda _: json.dumps(reply))
        self.assertEqual(rationales["growth_rationale"], "Growth starts at 21.43% and fades to 5.00%.")
        self.assertEqual(rationales["margin_rationale"], "Margins reach 33.00%.")
        self.assertEqual(citations, [{"chunk_id": "c1"}])

    def test_empty_or_fully_removed_fields_are_left_to_the_code_rationale(self):
        reply = {"growth_rationale": "Management targets 40% growth.", "margin_rationale": "  ", "citations": "c1"}
        self.assertEqual(write_driver_rationales(_prompt(), {"c1"}, lambda _: json.dumps(reply)), ({}, []))

    def test_a_failed_or_unparseable_call_returns_nothing(self):
        def fail(_):
            raise RuntimeError("API down")

        self.assertEqual(write_driver_rationales("p", {"c1"}, fail), ({}, []))
        self.assertEqual(write_driver_rationales("p", {"c1"}, lambda _: "not json"), ({}, []))


if __name__ == "__main__":
    unittest.main()
