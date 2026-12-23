"""Turns the screened draft into the chat message: filled slots, numbered sources, and where the answer comes from."""

import logging
from typing import List, Tuple

from app.agents.shared.citations import CitationRegistry, SourceRef, strip_markers
from app.agents.shared.facts import SLOT, fill_slots
from app.agents.specialized.lead_synthesizer.report_citations import ReportCiter
from app.agents.specialized.report_answerer.context import AnswerContext, covered_topics, depends_on_price
from app.agents.specialized.report_answerer.state_report_answerer import ReportAnswer, ReportRecord
from app.agents.specialized.report_answerer.write import DraftAnswer

logger = logging.getLogger("finance_agent.agents.report_answerer")

FAILED_MESSAGE = "I could not write an answer just now. Your report is not affected; please ask again."


def assemble_answer(draft: DraftAnswer, record: ReportRecord, context: AnswerContext) -> ReportAnswer:
    if draft.status == "failed":
        return ReportAnswer("failed", FAILED_MESSAGE)
    if draft.status == "not_in_report":
        return ReportAnswer("not_in_report", _not_in_report(draft, record))
    text, sources = _cite(draft.template, record, context)
    parts = [text]
    if draft.missing:
        parts.append(f"Not in the report: {draft.missing}.")
    if draft.dropped:
        what = "One statement" if draft.dropped == 1 else f"{draft.dropped} statements"
        parts.append(f"{what} could not be checked against the report and {'was' if draft.dropped == 1 else 'were'} left out.")
    parts.append(_origin(draft.template, record, context))
    return ReportAnswer("answered", "\n\n".join(parts), sources)


def _cite(template: str, record: ReportRecord, context: AnswerContext) -> Tuple[str, List[SourceRef]]:
    """The filled text with each value's own source; without sources when they cannot be resolved."""
    citer = ReportCiter(CitationRegistry(), record.fiscal_year, **record.outputs)
    text = fill_slots(template, context.facts, after=lambda fact: citer.fact(fact.source))
    try:
        return citer.registry.finalize(text)
    except Exception as e:
        logger.exception(f"Answer sources for {record.ticker} could not be resolved ({e!r}).")
        return strip_markers(text) + "\n\nThe filing sources could not be attached to this answer.", []


def _report_name(record: ReportRecord) -> str:
    day = record.report_date
    return f"{record.company_name} FY{record.fiscal_year} report of {day.day} {day:%B %Y}"


def _year_end(record: ReportRecord) -> str:
    """Says which year "FY2026" is: a filer whose year ends in January may call the same year fiscal 2025."""
    day = record.year_end
    return f" FY{record.fiscal_year} is the year ended {day.day} {day:%B %Y}." if day is not None else ""


def _origin(template: str, record: ReportRecord, context: AnswerContext) -> str:
    used = [context.facts.get(fact_id) for _, fact_id, _ in SLOT.findall(template)]
    price = " Share price and fair value are as of the report date." if any(
        fact is not None and depends_on_price(fact) for fact in used) else ""
    return f"_From the {_report_name(record)}.{_year_end(record)}{price}_"


def _not_in_report(draft: DraftAnswer, record: ReportRecord) -> str:
    if draft.unsupported:
        opening = f"I could not back an answer with a figure, rating or quote from the {_report_name(record)}."
    elif draft.missing:
        opening = f"This is not in the {_report_name(record)}: {draft.missing}."
    else:
        opening = f"This is not in the {_report_name(record)}."
    topics = covered_topics(record)
    listed = topics[0] if len(topics) == 1 else ", ".join(topics[:-1]) + " and " + topics[-1] if topics else ""
    covers = f" That report covers {listed}." if listed else ""
    return f"{opening}{_year_end(record)}{covers} I only looked in the report; the 10-K itself may say more."


__all__ = ["FAILED_MESSAGE", "assemble_answer"]
