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
from app.agents.specialized.forecasting_analyst.write import (
    NO_RATIONALES,
    render_write_prompt,
    write_driver_rationales,
)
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
    return render_write_prompt(
        ticker="AAPL", fiscal_year=2025, baseline=baseline,
        build=build_forecast(baseline, screen.drivers, DEFAULT_TERMINAL_GROWTH), screen=screen,
        mdna=assess_mdna_guidance(CHUNKS), chunks=CHUNKS, terminal_growth=DEFAULT_TERMINAL_GROWTH,
    )


def _write(prompt, reply):
    return write_driver_rationales(prompt, lambda _: json.dumps(reply))


class TestRenderWritePrompt(unittest.TestCase):
    def test_shows_the_applied_path_as_slots_and_only_the_cited_excerpts(self):
        prompt = _prompt()
        self.assertTrue(prompt.text.startswith("Write the growth and margin rationale for the AAPL FY2025 forecast."))
        self.assertIn("{forecast_revenue_growth_FY2026}: Forecast revenue growth, FY2026 = 7.0%", prompt.text)
        self.assertIn("{forecast_operating_margin_FY2028}: Forecast operating margin, FY2028 = 33.0%", prompt.text)
        self.assertIn("{baseline_revenue_growth}: Latest audited revenue growth, FY2025", prompt.text)
        self.assertIn("{forecast_revenue_cagr}: Forecast revenue CAGR, FY2025 to FY", prompt.text)  # from base-year revenue
        self.assertEqual(prompt.text.count("\n[c1] "), 1)
        self.assertNotIn("[c2]", prompt.text)
        self.assertEqual(prompt.shown_chunk_ids, {"c1"})

    def test_a_clamped_driver_shows_the_value_used_not_the_proposal(self):
        prompt = _prompt(revenue_growth_pct=[40.0, 8.0, 7.0, 6.0, 5.0])
        self.assertIn("revenue_growth year 1 was clamped", prompt.text)
        self.assertIn("{screen_1_applied}: Screen clamped revenue_growth year 1 (FY2026): value used = 21.4%",
                      prompt.text)
        self.assertNotIn("40.0%", prompt.text)
        self.assertNotIn("40%", prompt.text)


class TestWriteDriverRationales(unittest.TestCase):
    def test_slots_fill_and_typed_figures_drop_their_sentence(self):
        prompt = _prompt(revenue_growth_pct=[40.0, 8.0, 7.0, 6.0, 5.0])
        reply = {
            "growth_rationale": "Growth starts at {forecast_revenue_growth_FY2026} and fades to "
                                "{forecast_revenue_growth_FY2030}. Management targets 40% growth.",
            "margin_rationale": "Margins reach {forecast_operating_margin_FY2028}. Margins reach 33.0%.",
            "citations": [{"chunk_id": "c1"}, {"chunk_id": "c2"}, "c1"],
        }
        result = _write(prompt, reply)
        self.assertEqual(result.texts["growth_rationale"], "Growth starts at 21.4% and fades to 5.0%.")
        self.assertEqual(result.texts["margin_rationale"], "Margins reach 33.0%.")
        self.assertEqual(result.slots["margin_rationale"], "Margins reach {forecast_operating_margin_FY2028}.")
        self.assertEqual(result.citations, [{"chunk_id": "c1"}])
        self.assertEqual((result.counts.sentences, result.counts.known_figures, result.counts.invented_figures),
                         (4, 1, 1))  # 33.0% is the forecast's own margin, 40% was a rejected proposal

    def test_a_guidance_figure_is_kept_only_inside_a_quote_that_matches_the_guidance(self):
        reply = {
            "growth_rationale": "Management expects \"capital expenditures of approximately $14 billion in fiscal "
                                "2026\". Management expects \"capital expenditures of about $16 billion\". "
                                "Management expects capital expenditures of approximately $14 billion.",
        }
        result = _write(_prompt(), reply)
        self.assertEqual(result.texts["growth_rationale"], "Management expects \"capital expenditures of "
                                                           "approximately $14 billion in fiscal 2026\".")

    def test_unknown_slots_drop_their_sentence(self):
        reply = {"growth_rationale": "Growth is {forecast_revenue_growth_FY2031}. Base is {baseline_revenue}."}
        self.assertEqual(_write(_prompt(), reply).texts["growth_rationale"], "Base is $416.2B.")

    def test_empty_or_fully_removed_fields_are_left_to_the_code_rationale(self):
        reply = {"growth_rationale": "Management targets 40% growth.", "margin_rationale": "  ", "citations": "c1"}
        result = _write(_prompt(), reply)
        self.assertEqual((result.texts, result.slots, result.citations), ({}, {}, []))

    def test_a_failed_or_unparseable_call_returns_nothing(self):
        def fail(_):
            raise RuntimeError("API down")

        self.assertEqual(write_driver_rationales(_prompt(), fail), NO_RATIONALES)
        self.assertEqual(write_driver_rationales(_prompt(), lambda _: "not json"), NO_RATIONALES)


if __name__ == "__main__":
    unittest.main()
