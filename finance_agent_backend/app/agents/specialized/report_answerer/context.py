"""What one answer may rest on: the run's figures, ratings and verified quotes, and the prose the model may read.

The finished report and its tables are left out on purpose: a model copies the figures it sees there instead of
writing slots. The agents' own prose is shown in slot form.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.agents.shared.facts import Fact, FactList, WordFact, merge_facts
from app.agents.specialized.lead_synthesizer.write import run_facts, verified_quotes
from app.agents.specialized.report_answerer.findings import report_findings, report_quotes
from app.agents.specialized.report_answerer.state_report_answerer import ReportRecord

MAX_TURNS = 4  # earlier messages shown, so "why?" and "its debt" can be understood
MAX_TURN_CHARS = 600
# What each output lets a report answer, in words for the "not in the report" reply.
COVERAGE = (
    ("financial_audit", "the audited financial statements"),
    ("business_moat", "the business, its segments and its moat"),
    ("risk_audit", "the risk factors"),
    ("forecast", "the forecast"),
    ("dcf_valuation", "the valuation"),
)


@dataclass(frozen=True)
class AnswerContext:
    """The slots an answer may use, by kind, the filing text it may quote, and the agents' prose in slot form."""

    figures: FactList
    findings: FactList
    quotes: FactList
    facts: FactList  # all three together
    quote_texts: Tuple[str, ...]
    prose: Dict[str, str]


def build_context(record: ReportRecord) -> AnswerContext:
    out = record.outputs
    figures = run_facts(out.get("financial_audit"), out.get("forecast"), out.get("dcf_valuation"), out.get("business_moat"))
    findings, quotes = report_findings(out), report_quotes(out)
    texts = [fact.text for fact in quotes if isinstance(fact, WordFact)]
    texts += verified_quotes(out.get("business_moat"), out.get("risk_audit"))
    return AnswerContext(
        figures=figures, findings=findings, quotes=quotes, facts=merge_facts(figures, findings, quotes),
        quote_texts=tuple(dict.fromkeys(texts)), prose=_prose(record),
    )


def _prose(record: ReportRecord) -> Dict[str, str]:
    """The published prose and the agents' commentary in slot form; a field a code template wrote has none."""
    prose = {key.replace("_", " "): text for key, text in record.prose_slots.items()}
    audit, forecast = record.outputs.get("financial_audit"), record.outputs.get("forecast")
    valuation = record.outputs.get("dcf_valuation")
    if audit is not None:
        prose["auditor summary"] = audit.auditor_summary_slots
    if forecast is not None:
        prose.update({key.replace("_", " "): text for key, text in forecast.rationale_slots.items()})
    if valuation is not None:
        prose["valuation summary"] = valuation.valuation_summary_slots
    return {key: text for key, text in prose.items() if text}


def recent_turns(messages: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """The last few messages before the question, cut short (an earlier report is long)."""
    turns = []
    for message in list(messages or [])[:-1][-MAX_TURNS:]:
        text = str(message.get("content") or "").strip()
        if text:
            turns.append({"role": message.get("role", "user"),
                          "content": text[:MAX_TURN_CHARS] + (" ..." if len(text) > MAX_TURN_CHARS else "")})
    return turns


def covered_topics(record: ReportRecord) -> List[str]:
    return [words for key, words in COVERAGE if record.outputs.get(key) is not None]


# Facts that move with the market price but are not themselves per-share values.
_PRICE_FACTS = frozenset({"upside", "valuation_stance", "market_implied_growth", "market_implied_margin_shift",
                          "market_implied_wacc"})


def depends_on_price(fact: Any) -> bool:
    return fact.id in _PRICE_FACTS or (isinstance(fact, Fact) and fact.unit == "usd_per_share")


__all__ = ["AnswerContext", "build_context", "covered_topics", "depends_on_price", "recent_turns"]
