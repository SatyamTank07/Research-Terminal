"""The answer's write step: one model call answers in fact slots, code screens it, and one repair call at most.

Every sentence must rest on a slot or a filing quote. One that does not, that types a figure, or that gives a figure
another line's name or year, goes back once to be rewritten and is then dropped. When nothing is left, the report does not hold the answer.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

from app.agents.shared.facts import Fact, FactList, format_fact, render_fact_block, screen_fields
from app.agents.shared.figures import contains_figure
from app.agents.shared.llm_call import parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.lead_synthesizer.write import strip_layout
from app.agents.specialized.report_answerer.context import AnswerContext, covered_topics, likely_figures, recent_turns
from app.agents.specialized.report_answerer.moat_answer import (
    MOAT_STATUS,
    READY_MADE,
    asks_about_a_moat,
    has_status,
    is_only_the_status,
    state_moat_status,
    without_the_moat,
)
from app.agents.specialized.report_answerer.state_report_answerer import AnswerStatus, ReportRecord

logger = logging.getLogger("finance_agent.agents.report_answerer")

MAX_MISSING_WORDS = 12


@dataclass(frozen=True)
class DraftAnswer:
    """The screened answer in slot form ("" when none survived) and what the model could not find."""

    status: AnswerStatus
    template: str = ""
    missing: str = ""
    dropped: int = 0  # sentences removed because they could not be checked
    unsupported: bool = False  # the model did answer, but nothing it wrote could be checked


def write_answer(
    question: str,
    record: ReportRecord,
    context: AnswerContext,
    complete: Callable[[str], str],
    messages: Optional[Sequence[Dict[str, Any]]] = None,
) -> DraftAnswer:
    """Asks for the answer and screens it. `complete` runs one JSON-mode call and is also the repair call."""
    prompt = render_prompt(
        "report_answerer", "write.j2",
        question=question.strip(), record=record, topics=covered_topics(record), turns=recent_turns(messages),
        prose=context.prose, findings_block=render_fact_block(context.findings),
        quotes_block=render_fact_block(context.quotes), figures_block=render_fact_block(context.figures),
        likely_block=render_fact_block(likely_figures(question, record, context.figures)),
        slot=lambda fact_id: f"{{{fact_id}}}" if fact_id in context.facts else "",
    )
    try:
        reply = parse_json_content(complete(prompt))
    except Exception as e:
        logger.warning(f"Answer call for {record.ticker} failed: {e!r}")
        return DraftAnswer("failed")
    if not isinstance(reply.get("answer"), str):
        logger.warning(f"Answer call for {record.ticker} returned no usable answer.")
        return DraftAnswer("failed")

    raw, missing = strip_layout(reply["answer"]), _short_phrase(reply.get("missing"))
    moat = record.outputs.get("business_moat")
    missing = without_the_moat(missing) if has_status(moat) else missing
    states_moat = has_status(moat) and asks_about_a_moat(question)
    if not raw:
        return DraftAnswer("answered", READY_MADE, missing) if states_moat else DraftAnswer("not_in_report", missing=missing)
    raw = _use_declared_slots(raw, reply.get("slots"), context.figures)
    result = screen_fields(
        {"answer": state_moat_status(raw, moat, context.quote_texts)}, context.facts, context.quote_texts, repair=complete,
        clean=lambda _, text: state_moat_status(strip_layout(text), moat, context.quote_texts), grounded=True,
    )["answer"]
    if result.dropped:
        logger.warning(f"Answer for {record.ticker}: removed {result.dropped} sentence(s) that could not be checked.")
    template = result.template
    if states_moat and MOAT_STATUS not in template:
        template = f"{READY_MADE}{chr(10) * 2 if template.startswith(('-', '*', '1.')) else ' '}{template}".strip()
    elif is_only_the_status(template) and not states_moat and MOAT_STATUS not in reply["answer"]:
        template = ""  # it only took the place of a verdict: no answer to what was asked
    if not template:
        return DraftAnswer("not_in_report", missing=missing, unsupported=not missing)
    return DraftAnswer("answered", template=template, missing=missing, dropped=result.dropped)


def _use_declared_slots(text: str, declared: Any, figures: FactList) -> str:
    """Puts the slot back where the model listed it in "slots" but then typed its value ("$3.6B"). Only an exact copy
    of the value counts, and only when no other listed slot shows the same one. Quoted phrases are left alone."""
    by_value: Dict[str, set] = {}
    for fact_id in declared if isinstance(declared, list) else []:
        fact = figures.get(str(fact_id).strip("{}"))
        if isinstance(fact, Fact):
            by_value.setdefault(format_fact(fact), set()).add(fact.id)
    slots = {value: f"{{{next(iter(ids))}}}" for value, ids in by_value.items() if len(ids) == 1}
    if not slots:
        return text
    values = "|".join(re.escape(value) for value in sorted(slots, key=len, reverse=True))
    pattern = re.compile(r"\"[^\"]*\"|“[^”]*”|(?<![\w.,$+-])(" + values + r")(?![\w%]|[.,]\d)")
    return pattern.sub(lambda m: slots[m.group(1)] if m.group(1) else m.group(0), text)


def _short_phrase(value: Any) -> str:
    """The model's own words for what is missing, kept only as a short phrase without figures or slots."""
    phrase = value.strip().rstrip(".") if isinstance(value, str) else ""
    if not phrase or len(phrase.split()) > MAX_MISSING_WORDS or "{" in phrase or "\n" in phrase or contains_figure(phrase):
        return ""
    return phrase


__all__ = ["DraftAnswer", "write_answer"]
