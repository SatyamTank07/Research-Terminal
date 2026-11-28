"""The agent's write step: one LLM call writes the growth and margin rationale over the screened drivers.

Code checks the prose: a sentence whose figures are absent from the write prompt (the applied drivers, the baseline,
the guidance and the cited excerpts) is removed, so the rationale cannot describe a number the screen changed. A
field left empty takes the code-written rationale in `assemble_forecast`.
"""

import logging
from typing import AbstractSet, Any, Callable, Dict, List, Sequence, Set, Tuple

from app.agents.shared.figures import collect_known_figures, strip_unverified_sentences
from app.agents.shared.filing.narrative_search import NarrativeChunkResult
from app.agents.shared.llm_call import parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.forecasting_analyst.modules.audited_baseline import ForecastBaseline
from app.agents.specialized.forecasting_analyst.modules.management_guidance import MdnaAssessment
from app.agents.specialized.forecasting_analyst.modules.revenue_and_margin_drivers import DriverScreenResult
from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastBuild

logger = logging.getLogger("finance_agent.agents.forecasting_analyst")

WRITE_FIELDS = ("growth_rationale", "margin_rationale")
MAX_EVIDENCE_CHUNKS = 4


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
) -> Tuple[str, Set[str]]:
    """The write prompt and the chunk ids it shows (the only ones the rationale may cite)."""
    by_id = {c.chunk_id: c for c in chunks}
    evidence = [by_id[cid] for cid in dict.fromkeys(screen.evidence_chunk_ids) if cid in by_id][:MAX_EVIDENCE_CHUNKS]
    shown = {c.chunk_id for c in evidence} | {g.chunk_id for g in mdna.quantified_guidance}
    prompt = render_prompt(
        "forecasting_analyst", "write.j2",
        ticker=ticker,
        fiscal_year=fiscal_year,
        baseline=baseline,
        drivers=build.drivers,
        horizon_years=build.schedule["forecast_horizon_years"],
        revenue_cagr_pct=build.schedule["revenue_cagr_pct"],
        terminal_growth=terminal_growth,
        adjustments=screen.adjustments,
        guidance=mdna.quantified_guidance,
        evidence=evidence,
    )
    return prompt, shown


def write_driver_rationales(
    prompt: str, shown_chunk_ids: AbstractSet[str], complete: Callable[[str], str]
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """The verified rationale fields (empty ones left out) and the citations of chunks the prompt showed. Never
    raises."""
    try:
        raw = parse_json_content(complete(prompt))
    except Exception as e:
        logger.warning(f"Forecast rationale LLM failed: {e}; using the code-written rationale.")
        return {}, []
    known = collect_known_figures(prompt)
    rationales: Dict[str, str] = {}
    for key in WRITE_FIELDS:
        text = raw.get(key)
        if not isinstance(text, str) or not text.strip():
            continue
        kept, removed = strip_unverified_sentences(text.strip(), known)
        if removed:
            logger.warning(f"Forecast {key}: removed {removed} sentence(s) citing figures absent from the prompt.")
        if kept.strip():
            rationales[key] = kept.strip()
    citations = raw.get("citations") if isinstance(raw.get("citations"), list) else []
    return rationales, [c for c in citations if isinstance(c, dict) and c.get("chunk_id") in shown_chunk_ids]
