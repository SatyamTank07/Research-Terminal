"""The agent's write step: one LLM call writes the growth and margin rationale over the screened drivers.

The prompt shows the applied forecast as fact slots; the model writes slots, never numbers, and code fills them.
A guidance figure may appear only inside a quoted phrase that matches a guidance sentence or excerpt the prompt
showed. Any other typed figure or unknown slot drops its sentence, so the rationale cannot describe a number the
screen changed. A field left empty takes the code-written rationale in `assemble_forecast`.
"""

import logging
from dataclasses import dataclass, field
from typing import AbstractSet, Any, Callable, Dict, List, Optional, Sequence, Tuple

from app.agents.shared.facts import FactList, render_fact_block, screen_and_fill
from app.agents.shared.filing.narrative_search import NarrativeChunkResult
from app.agents.shared.llm_call import parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.shared.prose_counts import ProseCounts, add_counts
from app.agents.specialized.forecasting_analyst.facts import forecast_facts
from app.agents.specialized.forecasting_analyst.modules.audited_baseline import ForecastBaseline
from app.agents.specialized.forecasting_analyst.modules.management_guidance import MdnaAssessment
from app.agents.specialized.forecasting_analyst.modules.revenue_and_margin_drivers import DriverScreenResult
from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastBuild

logger = logging.getLogger("finance_agent.agents.forecasting_analyst")

WRITE_FIELDS = ("growth_rationale", "margin_rationale")
MAX_EVIDENCE_CHUNKS = 4


@dataclass(frozen=True)
class WritePrompt:
    """The write prompt, the facts it offers, the chunk ids it shows and the texts a quoted figure must match."""

    text: str
    facts: FactList
    shown_chunk_ids: AbstractSet[str]
    quote_sources: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Rationales:
    """The screened rationale fields (filled), the same in slot form, the shown chunks they cite, and what the screen
    removed (None when the model wrote no rationale)."""

    texts: Dict[str, str]
    slots: Dict[str, str]
    citations: List[Dict[str, Any]]
    counts: Optional[ProseCounts] = None


NO_RATIONALES = Rationales({}, {}, [])


def render_write_prompt(
    *,
    ticker: str,
    fiscal_year: int,
    baseline: ForecastBaseline,
    build: ForecastBuild,
    screen: DriverScreenResult,
    mdna: MdnaAssessment,
    chunks: Sequence[NarrativeChunkResult],
    terminal_growth: float,
) -> WritePrompt:
    """The write prompt with its facts, the chunk ids it shows (the only ones the rationale may cite) and the
    guidance and excerpt texts a quoted figure must match."""
    by_id = {c.chunk_id: c for c in chunks}
    evidence = [by_id[cid] for cid in dict.fromkeys(screen.evidence_chunk_ids) if cid in by_id][:MAX_EVIDENCE_CHUNKS]
    shown = {c.chunk_id for c in evidence} | {g.chunk_id for g in mdna.quantified_guidance}
    horizon = build.schedule["forecast_horizon_years"]
    facts = forecast_facts(
        baseline=baseline, drivers=build.drivers, revenue_cagr_pct=build.schedule["revenue_cagr_pct"],
        horizon_years=horizon, terminal_growth=terminal_growth, adjustments=screen.adjustments,
    )
    text = render_prompt(
        "forecasting_analyst", "write.j2",
        ticker=ticker,
        fiscal_year=fiscal_year,
        horizon_years=horizon,
        margin_trend=baseline.margin_trend.replace("_", " "),
        adjustments=screen.adjustments,
        facts_block=render_fact_block(facts),
        guidance=mdna.quantified_guidance,
        evidence=evidence,
    )
    sources = tuple(g.sentence for g in mdna.quantified_guidance) + tuple(c.content for c in evidence)
    return WritePrompt(text, facts, frozenset(shown), sources)


def write_driver_rationales(prompt: WritePrompt, complete: Callable[[str], str]) -> Rationales:
    """The screened rationale fields (empty ones left out) and the citations of chunks the prompt showed. Never
    raises."""
    try:
        raw = parse_json_content(complete(prompt.text))
    except Exception as e:
        logger.warning(f"Forecast rationale LLM failed: {e}; using the code-written rationale.")
        return NO_RATIONALES
    texts: Dict[str, str] = {}
    slots: Dict[str, str] = {}
    counts: List[ProseCounts] = []
    for key in WRITE_FIELDS:
        result = screen_and_fill(raw.get(key) if isinstance(raw.get(key), str) else None,
                                 prompt.facts, prompt.quote_sources, prompt=prompt.text)
        if result.dropped:
            logger.warning(f"Forecast {key}: removed {result.dropped} sentence(s) with a typed figure or unknown slot.")
        if result.counts.sentences:
            counts.append(result.counts)
        if result.text:
            texts[key], slots[key] = result.text, result.template
    citations = raw.get("citations") if isinstance(raw.get("citations"), list) else []
    cited = [c for c in citations if isinstance(c, dict) and c.get("chunk_id") in prompt.shown_chunk_ids]
    return Rationales(texts, slots, cited, add_counts(counts) if counts else None)
