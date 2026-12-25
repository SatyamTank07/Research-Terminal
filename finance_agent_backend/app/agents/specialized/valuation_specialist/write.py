"""The agent's write step: one LLM call turns the code-built valuation into commentary; a template backs it up.

The prompt shows the valuation as fact slots; the model writes slots, never numbers, and code fills them, dropping
a sentence with a typed figure or an unknown slot. The screened commentary must still reach the minimum length, else
the template is used.
"""

import logging
import re
from dataclasses import dataclass, replace
from typing import Callable, Literal, Optional

from app.agents.shared.facts import format_value, render_fact_block, screen_and_fill
from app.agents.shared.prompts import render_prompt
from app.agents.shared.prose_counts import ProseCounts
from app.agents.specialized.valuation_specialist.facts import valuation_facts
from app.agents.specialized.valuation_specialist.state_valuation_specialist import ValuationBuild

logger = logging.getLogger("finance_agent.agents.valuation_specialist")

MIN_COMMENTARY_CHARS = 200
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?=\s|$)")
CommentarySource = Literal["llm", "template"]


def trim_to_complete_sentence(text: str) -> str:
    """Drops a trailing fragment left when the completion hit its token cap mid-sentence."""
    text = text.strip()
    ends = list(_SENTENCE_END.finditer(text))
    if not ends or ends[-1].end() == len(text):
        return text
    return text[: ends[-1].end()].rstrip()


@dataclass(frozen=True)
class Commentary:
    """The commentary, its slot form (empty when the template wrote it), who wrote it, and what the screen removed from
    the model's text, also when the template took its place (None when the model wrote nothing)."""

    text: str
    slots: str
    source: CommentarySource
    counts: Optional[ProseCounts] = None


def write_valuation_summary(build: ValuationBuild, complete: Callable[[str], str]) -> Commentary:
    """Commentary over the final figures. A failed, empty or too-short (after the screen) completion falls back to
    the template."""
    facts = valuation_facts(build)
    counts: Optional[ProseCounts] = None
    try:
        prompt = render_prompt("valuation_specialist", "write.j2", v=build, facts_block=render_fact_block(facts))
        result = screen_and_fill(trim_to_complete_sentence(complete(prompt) or ""), facts, prompt=prompt)
        counts = result.counts if result.counts.sentences else None
        if result.dropped:
            logger.warning(f"Valuation commentary for {build.ticker}: removed {result.dropped} sentence(s) with a "
                           "typed figure or unknown slot.")
        if len(result.text) >= MIN_COMMENTARY_CHARS:
            return Commentary(result.text, result.template, "llm", counts)
        logger.warning(f"Valuation commentary for {build.ticker} too short ({len(result.text)} chars); using template.")
    except Exception as e:
        logger.warning(f"Valuation commentary LLM failed for {build.ticker}: {e}; using template.")
    return replace(template_commentary(build), counts=counts)


def template_commentary(build: ValuationBuild) -> Commentary:
    return Commentary(summarize_from_template(build), "", "template")


def _m(value: float) -> str:
    return format_value(value, "usd_m")


def summarize_from_template(v: ValuationBuild) -> str:
    """Deterministic commentary used when the LLM call fails or returns too little."""
    w = v.wacc_audit
    enterprise = (
        f"Valuation bridge: the base-case DCF implies an enterprise value of {_m(v.enterprise_value)}, "
        f"of which {v.terminal_value_pct_of_ev:.1f}% comes from the terminal value "
        f"({v.terminal_method.replace('_', ' ')}, {v.terminal_growth_rate * 100:.1f}% perpetual growth). "
    )
    minority = ("with noncontrolling interests not read and not subtracted" if v.noncontrolling_interests is None
                else f"and noncontrolling interests of {_m(v.noncontrolling_interests)}")
    if v.net_debt is None:
        enterprise += ("Net debt is unknown because a debt or cash line could not be read or confirmed, so no equity value, "
                       "per-share value or stance is stated.")
    elif v.implied_fair_value_per_share is None:
        enterprise += (
            f"After {'net debt' if v.net_debt > 0 else 'net cash'} of {_m(abs(v.net_debt))} {minority}, "
            f"equity value is {_m(v.equity_value)}. The share count is unknown "
            "because it could not be read or confirmed, so no per-share value or stance is stated."
        )
    else:
        enterprise += (
            f"After {'net debt' if v.net_debt > 0 else 'net cash'} of {_m(abs(v.net_debt))} {minority}, "
            f"equity value is {_m(v.equity_value)}, or "
            f"${v.implied_fair_value_per_share:.2f} per share."
        )
    paragraphs = [
        enterprise,
        f"Hurdle rate: the applied discount rate is {w.wacc_pct:.2f}% ({w.wacc_source.replace('_', ' ')}); "
        f"CAPM cost of equity is {w.cost_of_equity_pct:.2f}% (beta {w.beta:.2f}, Rf {w.risk_free_rate_pct:.2f}%, "
        f"ERP {w.equity_risk_premium_pct:.2f}%) and after-tax cost of debt is {w.cost_of_debt_after_tax_pct:.2f}% "
        f"at a {w.debt_weight_pct:.1f}% debt weight.",
    ]
    grids = "WACC x growth and WACC x RONIC grids" if v.ronic_sensitivity_matrix_markdown else "WACC x growth grid"
    if v.bear_fair_value is not None and v.bull_fair_value is not None:
        paragraphs.append(
            f"Range: bear ${v.bear_fair_value:.2f}, base ${v.implied_fair_value_per_share:.2f}, "
            f"bull ${v.bull_fair_value:.2f}; probability-weighted ${v.probability_weighted_fair_value:.2f}. "
            f"The {grids} bracket the base case."
        )
    if v.implied_fair_value_per_share is not None:  # no margin of safety without a per-share value
        if v.current_share_price is not None:
            paragraphs.append(
                f"Margin of safety: against a ${v.current_share_price:.2f} share price the base case implies "
                f"{v.upside_downside_pct:+.1f}% ({v.valuation_stance}). Reverse DCF: {v.reverse_dcf_summary}"
            )
        else:
            paragraphs.append("Margin of safety: no market price was available, so no upside or stance is stated.")
    if v.data_quality.warnings:
        paragraphs.append("Caveats: " + " ".join(v.data_quality.warnings))
    return "\n\n".join(paragraphs)
