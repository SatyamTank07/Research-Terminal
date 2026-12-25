"""The agent's write step: one LLM call writes the five-paragraph auditor summary over the final audit.

The write prompt shows the final audit's figures as fact slots (after the judge's proposals were screened and the
audit re-run) and what was applied or rejected, so the summary can never describe a number that changed after it
was written. The model writes slots, never numbers; code fills them and drops a sentence with an unknown slot or a
typed figure. An empty or failed reply takes the code-written summary.
"""

import json
import logging
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.agents.shared.facts import FactList, SlotResult, format_value, period_id, render_fact_block, screen_fields
from app.agents.shared.llm_call import parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.shared.prose_counts import ProseCounts, add_counts
from app.agents.specialized.financial_auditor.facts import describe_audit
from app.agents.specialized.financial_auditor.modules.balance_sheet_strength import BalanceSheetResult
from app.agents.specialized.financial_auditor.unread import Line, drop_sentences, speaks_of_the_unknown, unknown_lines

logger = logging.getLogger("finance_agent.agents.financial_auditor")

SUMMARY_LABELS = (
    "Earnings Quality",
    "Cash Flow Durability",
    "Margins & Cost Structure",
    "Balance Sheet & Returns",
    "Forensic Findings & Monitoring",
)
MAX_LISTED_FINDINGS = 5


def render_write_prompt(
    *,
    ticker: str,
    fiscal_year: int,
    audit: Dict[str, Any],
    facts: FactList,
    reconciliation_log: List[str],
    restatement_notes: List[str],
) -> str:
    return render_prompt(
        "financial_auditor", "write.j2",
        ticker=ticker,
        fiscal_year=fiscal_year,
        context_json=json.dumps(describe_audit(audit), default=str),
        facts_block=render_fact_block(facts),
        reconciliation_log=reconciliation_log,
        restatement_notes=restatement_notes,
        labels=SUMMARY_LABELS,
        unknown=[line.name for line in unknown_lines(facts, fiscal_year)],
        fcf_change_known=period_id("fcf_dollar_change", fiscal_year) in facts,
    )


def write_auditor_summary(
    prompt: str, facts: FactList, complete: Callable[[str], str], repair: Optional[Callable[[str], str]] = None,
    unknown: Sequence[Line] = (),
) -> Optional[SlotResult]:
    """The screened summary (filled text and slot form), or None when the reply is empty or fails; its text is empty when
    no sentence passed. Sentences removed by the screen get one repair call (`repair`, else `complete`); one that speaks of an `unknown`
    line, or says the company did not disclose something, is removed for good. Never raises."""
    try:
        raw = parse_json_content(complete(prompt))
    except Exception as e:
        logger.warning(f"Auditor summary LLM failed: {e}; using the code-written summary.")
        return None
    text = raw.get("auditor_summary")
    if not isinstance(text, str) or not text.strip():
        return None

    def clean(_: str, written: str) -> str:
        return drop_sentences(written, lambda sentence: speaks_of_the_unknown(sentence, facts, unknown))[0]

    text, baseless = drop_sentences(text, lambda sentence: speaks_of_the_unknown(sentence, facts, unknown))
    result = screen_fields({"auditor_summary": text}, facts, repair=repair or complete, clean=clean,
                           prompt=prompt)["auditor_summary"]
    if baseless:
        logger.warning(f"Auditor summary: removed {baseless} sentence(s) about a figure that is unknown.")
        result = replace(result, counts=add_counts(
            [result.counts, ProseCounts(sentences=baseless, baseless_claims=baseless, lost=baseless)]))
    if result.dropped:
        logger.warning(f"Auditor summary: removed {result.dropped} sentence(s) with a typed figure or unknown slot "
                       "after the repair call.")
    return result


def _money(value: Optional[float]) -> str:
    return "n/a" if value is None else format_value(value, "usd_m")


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else format_value(value, "pct")


def code_summary(audit: Dict[str, Any]) -> str:
    """Five labelled paragraphs written from the final audit's own figures."""
    history = audit["multi_year_history"]
    latest, prior = history[-1], (history[-2] if len(history) > 1 else None)
    year = latest["fiscal_year"]
    quality = next((q for q in audit["earnings_quality"] if q["fiscal_year"] == year), {})
    bs = audit["balance_sheet"]
    returns = audit["profitability_and_return_ratios"]
    solvency = audit["solvency_and_liquidity_ratios"]

    labels = [a["label"] for a in quality.get("adjustments") or []]
    normalized = (
        f"After removing {', '.join(labels)}, normalized operating income is "
        f"{_money(quality.get('normalized_operating_income'))} and normalized net income "
        f"{_money(quality.get('normalized_net_income'))}."
        if labels else "No one-off items were normalized."
    )
    earnings = (
        f"FY{year} operating income was {_money(latest['operating_income'])} and net income "
        f"{_money(latest['net_income'])}. {normalized} Accruals were {_money(quality.get('accruals'))}, "
        f"non-operating income {_pct(quality.get('non_operating_to_operating_income_pct'))} of operating income, "
        f"and the effective tax rate {_pct(returns.get('effective_tax_rate_pct'))}."
    )
    cash = (
        f"Operating cash flow was {_money(latest['operating_cash_flow'])} against net income of "
        f"{_money(latest['net_income'])}; free cash flow was {_money(latest['free_cash_flow'])}"
        + (f" versus {_money(prior['free_cash_flow'])} in FY{prior['fiscal_year']}" if prior else "")
        + f", and SBC-adjusted free cash flow {_money(quality.get('sbc_adjusted_fcf'))}."
    )
    margins = (
        f"Gross margin was {_pct(latest.get('gross_margin_pct'))} and operating margin "
        f"{_pct(latest['operating_margin_pct'])}"
        + (f", against {_pct(prior['operating_margin_pct'])} in FY{prior['fiscal_year']}" if prior else "")
        + f"; revenue growth was {_pct(latest.get('revenue_growth_pct'))}."
    )
    current_ratio = solvency.get("current_ratio")
    unread = ", ".join(BalanceSheetResult.model_validate(bs).unread_net_debt_lines)
    if bs["total_liquid_cash"] is None and bs["total_debt"] is not None:
        debt = (f"Total debt was {_money(bs['total_debt'])}; liquid cash and net debt are unknown because {unread} could "
                "not be read or confirmed.")
    elif bs["total_liquid_cash"] is None:
        debt = f"Liquid cash, total debt and net debt are unknown because {unread} could not be read or confirmed."
    elif bs["net_debt"] is None:
        debt = (f"Liquid cash (cash plus marketable securities) was {_money(bs['total_liquid_cash'])}; total and net "
                f"debt are unknown because {unread or 'a debt line'} could not be read or confirmed.")
    else:
        position = "net cash" if bs["net_cash_position"] else "net debt"
        debt = (f"Liquid cash (cash plus marketable securities) was {_money(bs['total_liquid_cash'])} against total "
                f"debt of {_money(bs['total_debt'])}, a {position} position of {_money(abs(bs['net_debt']))}.")
    balance = (
        f"{debt} The current ratio is "
        f"{'n/a' if current_ratio is None else format_value(current_ratio, 'x')}; ROIC is "
        f"{_pct(returns.get('roic_pct'))} on {returns.get('capital_basis')} capital and ROE "
        f"{_pct(returns.get('roe_pct'))}."
    )
    severe = [f for f in audit["forensic_findings"] if f.get("severity") in ("high", "medium")]
    listed = "; ".join(f"{f['code']} ({f['severity']}, FY{f.get('fiscal_year')})" for f in severe[:MAX_LISTED_FINDINGS])
    more = f"; and {len(severe) - MAX_LISTED_FINDINGS} more" if len(severe) > MAX_LISTED_FINDINGS else ""
    findings = (
        f"High / medium findings, most severe first: {listed}{more}. See the findings table for each one's evidence."
        if severe else "No high or medium forensic findings; see the full findings table."
    )
    return "\n\n".join(
        f"**{label}** {text}" for label, text in zip(SUMMARY_LABELS, (earnings, cash, margins, balance, findings))
    )
