"""What one answer may rest on: the run's figures, ratings and verified quotes, and the prose the model may read.

The finished report and its tables are left out on purpose: a model copies the figures it sees there instead of
writing slots. The agents' own prose is shown in slot form.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.agents.shared.facts import Fact, FactList, WordFact, merge_facts
from app.agents.shared.moat_verdicts import without_moat_verdicts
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
    texts = list(dict.fromkeys(texts))
    prose, moat = _prose(record), out.get("business_moat")
    if moat is not None and moat.moat_is_open:  # a report saved before the writer's prose was screened may say "no moat"
        prose = {key: said for key, text in prose.items() if (said := without_moat_verdicts(text, texts).text)}
    return AnswerContext(
        figures=figures, findings=findings, quotes=quotes, facts=merge_facts(figures, findings, quotes),
        quote_texts=tuple(texts), prose=prose,
    )


def _prose(record: ReportRecord) -> Dict[str, str]:
    """The published prose and the agents' commentary in slot form; a field a code template wrote has none."""
    prose = {key.replace("_", " "): text for key, text in record.prose_slots.items()}
    audit, forecast = record.outputs.get("financial_audit"), record.outputs.get("forecast")
    valuation = record.outputs.get("dcf_valuation")
    if audit is not None:
        prose["auditor summary"] = audit.auditor_summary_slots
        prose["not read"] = audit.not_read or ""
    if forecast is not None:
        prose.update({key.replace("_", " "): text for key, text in forecast.rationale_slots.items()})
    if valuation is not None:
        prose["valuation summary"] = valuation.valuation_summary_slots
    return {key: text for key, text in prose.items() if text}


MAX_LIKELY_FIGURES = 25
MAX_LINES_SHOWN = 10
_LINE_WORDS = frozenset({"product", "service", "segment", "division", "brand", "business"})
_WORD = re.compile(r"[a-z]+|\d{4}")
_COMMON_WORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its many much of on or s so than that the "
    "their there this to was were what when which who why will with year fiscal fy company".split()
)


def likely_figures(question: str, record: ReportRecord, figures: FactList) -> FactList:
    """The figures whose labels share the most telling words with the question, best first.

    A full report offers hundreds of lines and a model overlooks the one asked for; these are repeated beside the
    question. A word few labels use counts more than a common one. The years the question names, else the report's own,
    break ties between the years of one line. A question about products or segments, which rarely names one, gets the
    largest revenue lines and segments of the report's year first. Every other figure stays in the full list.
    """
    asked = _words(question) - _words(f"{record.company_name} {record.ticker}")
    years = {word for word in asked if word.isdigit()} or {str(record.fiscal_year)}
    labels = [(fact, _words(fact.label)) for fact in figures]
    used = Counter(word for _, words in labels for word in words)
    scored = []
    for fact, words in labels:
        score = sum(math.log(1 + len(labels) / used[word]) for word in asked & words if not word.isdigit())
        if score > 0:
            extra_words = len([word for word in words - asked if not word.isdigit()])
            scored.append((-score, not years & words, extra_words, fact))
    scored.sort(key=lambda row: row[:3])
    lines = [fact for fact in figures if fact.subject and fact.unit == "usd_m" and fact.period == record.fiscal_year
             and fact.id.endswith(f"_revenue_FY{record.fiscal_year}")] if asked & _LINE_WORDS else []
    lines = sorted(lines, key=lambda fact: -fact.value)[:MAX_LINES_SHOWN]
    return FactList([*lines, *(fact for *_, fact in scored)][:MAX_LIKELY_FIGURES])


def _words(text: str) -> set:
    """Lower-case words without the common ones, a plural read as its singular, and the years."""
    words = _WORD.findall(text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words} - _COMMON_WORDS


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


__all__ = ["AnswerContext", "build_context", "covered_topics", "depends_on_price", "likely_figures", "recent_turns"]
