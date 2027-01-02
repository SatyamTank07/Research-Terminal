"""Tests for the Forecasting Analyst agent (mocked LLM, no network)."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from typing import Any, Dict, List, Union
from unittest.mock import patch

from app.agents.specialized.forecasting_analyst import ForecastingAnalystAgent
from app.agents.specialized.forecasting_analyst.agent_forecasting_analyst import (
    LLM_STEP_FAILED_WARNING,
    NO_ACCEPTED_DRIVERS_WARNING,
)
from app.agents.specialized.forecasting_analyst.context import (
    HEADING_BOUNDARY_WARNING,
    SEARCH_FALLBACK_WARNING,
    render_mdna_excerpts,
)
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.valuation_specialist import DCFValuationOutput, ValuationSpecialistAgent
from app.agents.specialized.forecasting_analyst.modules.audited_baseline import build_forecast_baseline
from app.agents.specialized.forecasting_analyst.modules.revenue_and_margin_drivers.verify import EMPTY_REPLY_ERROR
from app.agents.specialized.supervisor import DEFAULT_TERMINAL_GROWTH
from app.agents.specialized.forecasting_analyst.modules.management_guidance import assess_mdna_guidance
from tests.forecast_fixtures import (
    BOILERPLATE_CHUNK,
    GUIDANCE_CHUNK,
    HISTORY_CHUNK,
    make_aapl_audit,
    make_chunk,
    make_forecast_output,
)
from tests.lead_synthesizer.report_fixtures import mock_moat
from tests.valuation_fixtures import make_market

LOCATE = "app.agents.specialized.forecasting_analyst.context.locate_section_chunks"
RETRIEVE = "app.agents.specialized.forecasting_analyst.context.retrieve_10k_narrative"
JUDGE = "_run_judgement_llm"
WRITE = "_run_write_llm"
OFFLINE = RuntimeError("offline")
INFORMATIVE = [make_chunk("c1", GUIDANCE_CHUNK), make_chunk("c2", HISTORY_CHUNK)]
BOILERPLATE = [make_chunk("b1", BOILERPLATE_CHUNK)]
GOOD_PROPOSAL: Dict[str, Any] = {
    "revenue_growth_pct": [7.0, 6.5, 6.0, 5.0, 4.0],
    "operating_margin_pct": [32.0, 32.5, 33.0, 33.0, 33.0],
    "capex_pct_of_revenue": 3.5,
    "capex_citation_chunk_id": "c1",
    "evidence_chunk_ids": ["c1", "bogus"],
}
SHORT_PROPOSAL = {**GOOD_PROPOSAL, "revenue_growth_pct": [7.0, 6.0, 5.0, 4.0]}
RATIONALES: Dict[str, Any] = {
    "growth_rationale": "Management expects Services to outgrow Products; growth fades from "
                        "{forecast_revenue_growth_FY2026} to {forecast_revenue_growth_FY2030}.",
    "margin_rationale": "Margin rises to {forecast_operating_margin_FY2028} on Services mix.",
    "citations": [{"chunk_id": "c2"}, {"chunk_id": "bogus"}, {"chunk_id": "c1"}],
}


def _replies(*replies: Union[Dict[str, Any], str, Exception]) -> List[Any]:
    """Judge replies in call order: a dict is sent as JSON, a string as-is, an exception is raised."""
    return [json.dumps(r) if isinstance(r, dict) else r for r in replies]


class TestMoatInTheQuery(unittest.TestCase):
    """A moat that could not be confirmed is no evidence against growth, so the model that sets growth is not told of it."""

    def context_line(self, status, moat_type="None", durability="Indeterminate"):
        moat = mock_moat().model_copy(update={"moat_assessment": status, "economic_moat_type": moat_type, "moat_durability": durability})
        query = ForecastingAnalystAgent()._render_query(
            "AAPL", 2025, build_forecast_baseline(make_aapl_audit()), assess_mdna_guidance(INFORMATIVE), [], moat, None, 0.025)
        self.assertEqual("moat" in query.lower(), status in ("verified", "no_moat"))
        return next(line for line in query.split("\n") if line.startswith("Business context"))

    def test_each_status(self):
        segments = "Business context: segments iPhone, Services, Wearables, Home & Accessories, Mac, iPad"
        for status in ("unsupported", "not_assessed"):
            self.assertEqual(self.context_line(status), f"{segments}.")
        self.assertEqual(self.context_line("no_moat", durability="None"), f"{segments}; no moat found.")
        self.assertEqual(self.context_line("verified", "Network Effects", "Wide"), f"{segments}; moat Network Effects (Wide).")


class TestForecastingAnalystAgent(unittest.TestCase):
    def setUp(self):
        self.audit = make_aapl_audit()

    def _run(self, *replies, write=OFFLINE, chunks=INFORMATIVE, **kwargs):
        with patch(LOCATE, return_value=(chunks, "item_label")), \
                patch.object(ForecastingAnalystAgent, JUDGE, side_effect=_replies(*replies)) as judge, \
                patch.object(ForecastingAnalystAgent, WRITE, side_effect=_replies(write)) as writer:
            out = ForecastingAnalystAgent().forecast(
                ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, terminal_growth=DEFAULT_TERMINAL_GROWTH,
                **kwargs,
            )
        self.prompts = [c.args[0] for c in judge.call_args_list]
        self.write_prompts = [c.args[0] for c in writer.call_args_list]
        return out

    def test_system_prompt_asks_for_the_driver_json_without_tools(self):
        prompt = render_prompt("forecasting_analyst", "prompt_forecasting_analyst.j2")
        self.assertEqual(ForecastingAnalystAgent().get_system_prompt(), prompt)
        self.assertIn("WHOLE percent", prompt)
        self.assertIn('"revenue_growth_pct"', prompt)
        self.assertNotIn("_tool", prompt)

    def test_query_prompt_carries_baseline_guidance_and_risks(self):
        risk = SimpleNamespace(
            overall_risk_profile="High",
            identified_risks=[SimpleNamespace(
                risk_id="R1", severity="Severe", risk_title="China demand slowdown", financial_transmission=["Revenue"],
            )],
        )
        query = ForecastingAnalystAgent()._render_query(
            "AAPL", 2025, build_forecast_baseline(self.audit), assess_mdna_guidance(INFORMATIVE),
            render_mdna_excerpts(INFORMATIVE, keep_whole=set())[0], None, risk, 0.025,
        )
        self.assertIn("416,161", query)
        self.assertIn("We expect capital expenditures of approximately $14 billion", query)
        self.assertIn("R1 [Severe] China demand slowdown (hits: Revenue)", query)
        self.assertIn("[c2]", query)
        self.assertIn("2.50%", query)
        self.assertIn("Year-1 growth band: ", query)
        self.assertNotIn("%%", query)
        self.assertNotIn("rejected", query)

    def test_boilerplate_mdna_skips_the_llm(self):
        with patch(LOCATE, return_value=(BOILERPLATE, "item_label")), \
                patch.object(ForecastingAnalystAgent, JUDGE) as judge:
            out = ForecastingAnalystAgent().forecast(ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, terminal_growth=DEFAULT_TERMINAL_GROWTH)
        judge.assert_not_called()
        self.assertEqual(out.guidance_source, "historical_fade")
        self.assertEqual(out.forecast_horizon_years, 5)
        self.assertEqual(out.forecast_schedule[-1].projected_revenue_growth_pct, 2.5)
        self.assertEqual([s.name for s in out.scenarios], ["bull", "base", "bear"])
        self.assertEqual(out.projected_fcfs, out.scenarios[1].projected_fcfs)
        self.assertIn("forward-looking", out.growth_rationale)
        self.assertEqual(out.assumptions.da_source, "reported")

    def test_llm_drivers_are_screened_and_rebuilt_in_code(self):
        out = self._run(GOOD_PROPOSAL)
        self.assertEqual(len(self.prompts), 1)
        self.assertEqual(out.guidance_source, "mdna_informed")
        self.assertEqual([y.projected_revenue_growth_pct for y in out.forecast_schedule], [7.0, 6.5, 6.0, 5.0, 4.0])
        self.assertEqual([y.projected_ebit_margin_pct for y in out.forecast_schedule], [32.0, 32.5, 33.0, 33.0, 33.0])
        y1 = out.forecast_schedule[0]
        self.assertAlmostEqual(y1.projected_capex / y1.projected_revenue, 0.035, places=4)
        self.assertEqual(out.driver_adjustments, [])
        self.assertTrue(out.growth_rationale.startswith("Revenue growth runs from 7.00%"))
        self.assertEqual([c["chunk_id"] for c in out.citations], ["c1"])
        self.assertTrue(out.mdna_assessment.is_informative)

    def test_write_step_rationale_and_citations_describe_the_screened_drivers(self):
        out = self._run(GOOD_PROPOSAL, write=RATIONALES)
        self.assertEqual(len(self.write_prompts), 1)
        self.assertIn("{forecast_revenue_growth_FY2026}: Forecast revenue growth, FY2026 = 7.0%", self.write_prompts[0])
        self.assertEqual(out.growth_rationale,
                         "Management expects Services to outgrow Products; growth fades from 7.0% to 4.0%.")
        self.assertEqual(out.margin_rationale, "Margin rises to 33.0% on Services mix.")
        self.assertEqual(out.rationale_slots, {k: RATIONALES[k] for k in ("growth_rationale", "margin_rationale")})
        self.assertTrue(out.reinvestment_rationale.startswith("CapEx starts at"))
        # c2 is an Item 7 chunk the write prompt never showed, so the rationale may not cite it.
        self.assertEqual([c["chunk_id"] for c in out.citations], ["c1"])

    def test_failed_write_keeps_the_screened_forecast_with_code_rationales(self):
        out = self._run(GOOD_PROPOSAL)
        self.assertEqual(out.guidance_source, "mdna_informed")
        self.assertTrue(out.growth_rationale.startswith("Revenue growth runs from 7.00%"))
        self.assertTrue(out.margin_rationale.startswith("Operating margin moves from"))
        self.assertEqual(out.rationale_slots, {})

    def test_fade_paths_make_no_write_call(self):
        self._run(SHORT_PROPOSAL, SHORT_PROPOSAL)
        self.assertEqual(self.write_prompts, [])

    def test_out_of_band_drivers_are_clamped_and_logged_without_a_repair_call(self):
        out = self._run({**GOOD_PROPOSAL, "revenue_growth_pct": [40.0, 8.0, 7.0, 6.0, 5.0]})
        self.assertEqual(len(self.prompts), 1)
        self.assertEqual(out.forecast_schedule[0].projected_revenue_growth_pct, 21.43)
        adj = out.driver_adjustments[0]
        self.assertEqual((adj.driver, adj.year, adj.action), ("revenue_growth", 1, "clamped"))

    def test_rejected_proposal_gets_one_repair_call_with_the_screens_errors(self):
        out = self._run(SHORT_PROPOSAL, GOOD_PROPOSAL)
        self.assertEqual(len(self.prompts), 2)
        repair = self.prompts[1]
        self.assertIn("Your previous reply was rejected by the screen", repair)
        self.assertIn(json.dumps(SHORT_PROPOSAL), repair)
        self.assertIn("- revenue_growth_pct needs exactly 5 values, got 4.", repair)
        self.assertTrue(repair.startswith(self.prompts[0].rsplit("Reply with the JSON object", 1)[0]))
        self.assertEqual(out.guidance_source, "mdna_informed")
        self.assertEqual([y.projected_revenue_growth_pct for y in out.forecast_schedule], [7.0, 6.5, 6.0, 5.0, 4.0])

    def test_unparseable_reply_is_repaired(self):
        out = self._run("I am done.", GOOD_PROPOSAL)
        self.assertIn(EMPTY_REPLY_ERROR, self.prompts[1])
        self.assertEqual(out.guidance_source, "mdna_informed")

    def test_rejected_twice_falls_back_to_historical_fade(self):
        out = self._run(SHORT_PROPOSAL, SHORT_PROPOSAL)
        self.assertEqual(len(self.prompts), 2)
        self.assertEqual(out.guidance_source, "historical_fade")
        self.assertIn(NO_ACCEPTED_DRIVERS_WARNING, out.diagnostics.warnings)
        self.assertNotIn(LLM_STEP_FAILED_WARNING, out.diagnostics.warnings)
        self.assertEqual(out.driver_adjustments, [])

    def test_llm_failure_falls_back_to_fade(self):
        for replies in ((RuntimeError("API down"),), (SHORT_PROPOSAL, RuntimeError("API down"))):
            out = self._run(*replies)
            self.assertEqual(out.guidance_source, "historical_fade")
            self.assertEqual(
                out.diagnostics.warnings[-2:], [LLM_STEP_FAILED_WARNING, NO_ACCEPTED_DRIVERS_WARNING],
            )

    def test_high_risk_profile_deepens_bear_case(self):
        forecaster = ForecastingAnalystAgent()
        with patch(LOCATE, return_value=(BOILERPLATE, "item_label")):
            calm = forecaster.forecast(ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, terminal_growth=DEFAULT_TERMINAL_GROWTH)
            risky = forecaster.forecast(
                ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, terminal_growth=DEFAULT_TERMINAL_GROWTH,
                risk_audit=SimpleNamespace(overall_risk_profile="High", identified_risks=[]),
            )
        self.assertLess(risky.scenarios[2].cumulative_fcf, calm.scenarios[2].cumulative_fcf)
        self.assertEqual(risky.projected_fcfs, calm.projected_fcfs)

    @patch.object(ValuationSpecialistAgent, "_run_commentary_llm", side_effect=RuntimeError("offline"))
    def test_forecast_feeds_valuation(self, _llm):
        with patch(LOCATE, return_value=(BOILERPLATE, "item_label")):
            forecast = ForecastingAnalystAgent().forecast(
                ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, terminal_growth=DEFAULT_TERMINAL_GROWTH,
            )
        val = ValuationSpecialistAgent().value(
            ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, forecast=forecast,
            market=make_market(share_price=230.0, beta=1.24), terminal_growth_rate=DEFAULT_TERMINAL_GROWTH,
        )
        self.assertIsInstance(val, DCFValuationOutput)
        self.assertEqual(val.projected_fcfs, forecast.projected_fcfs)
        self.assertEqual(len(val.scenario_valuations), len(forecast.scenarios))
        self.assertGreater(val.implied_fair_value_per_share, 50.0)


class TestForecasterReadsItem7(unittest.TestCase):
    def setUp(self):
        self.audit = make_aapl_audit()

    def _forecast(self):
        return ForecastingAnalystAgent().forecast(
            ticker="AAPL", fiscal_year=2025, financial_audit=self.audit, terminal_growth=DEFAULT_TERMINAL_GROWTH,
        )

    def test_prompt_carries_whole_chunks_not_a_700_char_cut(self):
        tail = "Management expects the Services mix to lift operating margin through fiscal 2027."
        long_chunk = make_chunk("c3", "Net sales increased in every segment. " * 30 + tail)
        with patch(LOCATE, return_value=(INFORMATIVE + [long_chunk], "item_label")), \
                patch.object(ForecastingAnalystAgent, JUDGE, side_effect=RuntimeError("stop")) as judge:
            self._forecast()
        self.assertIn(tail, judge.call_args.args[0])

    def test_heading_located_section_warns_on_the_fade_path(self):
        with patch(LOCATE, return_value=(BOILERPLATE, "heading_boundary")):
            out = self._forecast()
        self.assertEqual(out.guidance_source, "historical_fade")
        self.assertIn(HEADING_BOUNDARY_WARNING, out.diagnostics.warnings)

    def test_heading_located_section_warns_on_the_llm_path(self):
        with patch(LOCATE, return_value=(INFORMATIVE, "heading_boundary")), \
                patch.object(ForecastingAnalystAgent, JUDGE, side_effect=_replies(GOOD_PROPOSAL)), \
                patch.object(ForecastingAnalystAgent, WRITE, side_effect=OFFLINE):
            out = self._forecast()
        self.assertEqual(out.guidance_source, "mdna_informed")
        self.assertIn(HEADING_BOUNDARY_WARNING, out.diagnostics.warnings)

    def test_unlocated_section_reads_the_search_excerpts_and_warns(self):
        with patch(LOCATE, return_value=([], "not_found")), patch(RETRIEVE, return_value=BOILERPLATE):
            out = self._forecast()
        self.assertEqual(out.mdna_assessment.chunk_count, 1)
        self.assertIn(SEARCH_FALLBACK_WARNING.format(ticker="AAPL", fiscal_year=2025), out.diagnostics.warnings)


class TestForecastSpec(unittest.TestCase):
    def test_passes_risk_and_the_runs_terminal_growth(self):
        from app.agents.pipeline.contract import Upstream
        from app.agents.specialized.forecasting_analyst import AGENT
        from tests.pipeline.fixtures import make_run_context

        risk = SimpleNamespace(overall_risk_profile="High", identified_risks=[])
        upstream = Upstream({"financial_audit": make_aapl_audit(), "business_moat": None, "risk_audit": risk},
                            AGENT.declared)
        with patch.object(ForecastingAnalystAgent, "forecast", return_value="forecast") as mock_forecast:
            self.assertEqual(AGENT.run(make_run_context(terminal_growth_rate=0.03), upstream), "forecast")
        kwargs = mock_forecast.call_args.kwargs
        self.assertIs(kwargs["risk_audit"], risk)
        self.assertAlmostEqual(kwargs["terminal_growth"], 0.03)

    def test_skips_without_an_audit(self):
        from app.agents.pipeline.node import make_agent_node
        from app.agents.specialized.forecasting_analyst import AGENT
        from tests.pipeline.fixtures import make_run_context

        state = {"run": SimpleNamespace(run_context=make_run_context()), "outputs": {"financial_audit": None}}
        update = asyncio.run(make_agent_node(AGENT)(state))
        self.assertIsNone(update["outputs"]["forecast"])
        self.assertIn("no audited financial statements", update["notes"][0].message)

    def test_skips_when_the_filing_prints_no_operating_income(self):
        from app.agents.pipeline.node import make_agent_node
        from app.agents.specialized.forecasting_analyst import AGENT
        from tests.pipeline.fixtures import make_run_context

        audit = make_aapl_audit()
        for year in audit.multi_year_history:
            year.operating_income = year.operating_margin_pct = None
            audit.data_quality.field_provenance[f"FY{year.fiscal_year}.operating_income"] = {"status": "not reported"}
        state = {"run": SimpleNamespace(run_context=make_run_context()), "outputs": {"financial_audit": audit}}
        with patch.object(ForecastingAnalystAgent, "forecast") as mock_forecast:
            update = asyncio.run(make_agent_node(AGENT)(state))
        mock_forecast.assert_not_called()
        self.assertIsNone(update["outputs"]["forecast"])
        self.assertEqual(update["notes"][0].kind, "skipped")
        self.assertIn("the filing does not print operating income (FY", update["notes"][0].message)

        audit.data_quality.field_provenance["FY2025.operating_income"]["status"] = "gap: low confidence"
        update = asyncio.run(make_agent_node(AGENT)(state))
        self.assertIn("operating income could not be read or confirmed from the filing (FY", update["notes"][0].message)

        audit.data_quality.field_provenance.clear()  # e.g. a transcribed audit: no "not reported" status
        update = asyncio.run(make_agent_node(AGENT)(state))
        self.assertIn("operating income is not available (FY", update["notes"][0].message)
        with self.assertRaisesRegex(ValueError, "needs operating income"):
            build_forecast_baseline(audit)

    def test_an_unread_base_year_capex_is_not_called_the_latest_year(self):
        audit = make_aapl_audit()
        audit.multi_year_history[-1].capital_expenditures = None
        forecast = make_forecast_output(audit=audit)
        self.assertIn("2-year audited level (latest year not readable", forecast.reinvestment_rationale)
        self.assertTrue(all(value is not None for value in forecast.projected_fcfs))

    def test_skips_when_no_year_has_readable_capex(self):
        from app.agents.pipeline.node import make_agent_node
        from app.agents.specialized.forecasting_analyst import AGENT
        from tests.pipeline.fixtures import make_run_context

        audit = make_aapl_audit()
        for year in audit.multi_year_history:
            year.capital_expenditures = None
        state = {"run": SimpleNamespace(run_context=make_run_context()), "outputs": {"financial_audit": audit}}
        update = asyncio.run(make_agent_node(AGENT)(state))
        self.assertEqual(update["notes"][0].kind, "skipped")
        self.assertIn("capital expenditures could not be read", update["notes"][0].message)

        for year in audit.multi_year_history:
            audit.data_quality.field_provenance[f"FY{year.fiscal_year}.capital_expenditures"] = {"status": "not reported"}
        update = asyncio.run(make_agent_node(AGENT)(state))
        self.assertIn("the filing does not print capital expenditures", update["notes"][0].message)

    def test_failure_is_recorded_not_raised(self):
        from app.agents.pipeline.node import make_agent_node
        from app.agents.specialized.forecasting_analyst import AGENT
        from tests.pipeline.fixtures import make_run_context

        state = {"run": SimpleNamespace(run_context=make_run_context()), "outputs": {"financial_audit": make_aapl_audit()}}
        with patch.object(ForecastingAnalystAgent, "forecast", side_effect=ValueError("base_revenue must be positive")):
            update = asyncio.run(make_agent_node(AGENT)(state))
        self.assertIsNone(update["outputs"]["forecast"])
        self.assertIn("Forecasting Analyst failed (ValueError: base_revenue must be positive)", update["notes"][0].message)

    def test_status_message(self):
        from app.agents.specialized.forecasting_analyst import AGENT

        message, _ = AGENT.milestone(make_forecast_output())
        self.assertIn("5-year UFCF forecast", message)
        self.assertIn("historical fade", message)
        self.assertIn("3 scenarios", message)
        self.assertEqual(AGENT.milestone(None), ("Forecast unavailable", None))


if __name__ == "__main__":
    unittest.main()
