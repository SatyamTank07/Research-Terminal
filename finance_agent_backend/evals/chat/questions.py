"""The question templates, asked about every report, and how an answer is graded.

The answer is written in slots, so code can see which row and year it used: a right-looking figure from the wrong year
is wrong, and so is a figure in a sentence that names another line or year. What code cannot judge is a sentence that carries no slot and no quote; those are listed to be read,
and so is every figure whose sentence shares no word with the figure's own label.
"""

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Iterable, List, Literal, Optional, Sequence, Tuple

from app.agents.shared.facts import SLOT, Fact, FactList, has_support, mislabelled, name_words, split_sentences
from app.agents.specialized.report_answerer import ReportRecord
from app.agents.specialized.report_answerer.context import AnswerContext
from app.agents.specialized.report_answerer.write import DraftAnswer

Verdict = Literal["right", "partial", "missed", "wrong", "failed"]


@dataclass(frozen=True)
class Question:
    """`needs`: every group must be met by at least one of its slots. No groups = the report cannot answer it."""

    id: str
    text: str
    needs: Tuple[FrozenSet[str], ...] = ()
    read: bool = False  # an explanation: a person has to judge it


@dataclass(frozen=True)
class Grade:
    question: Question
    verdict: Verdict
    detail: str = ""
    bare_sentences: Tuple[str, ...] = field(default=())  # no slot and no filing quote behind them
    odd_labels: Tuple[str, ...] = field(default=())  # "label | sentence": the figure may stand under a wrong name


def _group(facts: FactList, *ids: str, prefix: Optional[str] = None) -> FrozenSet[str]:
    found = {fact_id for fact_id in ids if fact_id in facts}
    return frozenset(found | {f.id for f in facts if prefix and f.id.startswith(prefix)})


def _middle_segment(record: ReportRecord, facts: FactList) -> Optional[Tuple[str, str]]:
    """(name, slot) of the middle segment by revenue: neither the obvious largest one nor a leftover."""
    ending = " segment, revenue"
    rows = sorted((f.value, f.label.split(ending)[0], f.id) for f in facts
                  if isinstance(f, Fact) and f.id.startswith("segment_") and f.id.endswith(f"_revenue_FY{record.fiscal_year}")
                  and ending in f.label)
    return rows[len(rows) // 2][1:] if rows else None


def _largest_line(record: ReportRecord, facts: FactList) -> FrozenSet[str]:
    """The slots of the largest revenue line; when it is part of a printed group ("Data Center: Compute, Networking"),
    the largest group is right too."""
    year = record.fiscal_year
    moat = record.outputs.get("business_moat")
    lines = [line for line in moat.revenue_lines if line.fiscal_year == year] if moat is not None else []
    parents = {line.parent for line in lines}
    if not lines:
        return frozenset()
    best = {max(group, key=lambda line: line.revenue).name for group in (
        [line for line in lines if line.name not in parents], [line for line in lines if line.parent is None]) if group}
    return frozenset(f.id for f in facts if isinstance(f, Fact) and f.id.startswith("revenue_line_")
                     and f.id.endswith(f"_FY{year}") and f.label.split(" revenue line")[0] in best)


def questions_for(record: ReportRecord, context: AnswerContext) -> List[Question]:
    """The same templates for every company; one is left out when the report has no such line to ask about."""
    facts, year, company = context.facts, record.fiscal_year, record.company_name
    threat = getattr(record.outputs.get("risk_audit"), "primary_threat_risk_id", None)
    asked: List[Question] = [
        Question("figure", f"What was {company}'s free cash flow in FY{year - 1}?",
                 (_group(facts, f"free_cash_flow_FY{year - 1}"),)),
        Question("change", f"How much did {company}'s revenue grow in FY{year}?",
                 (_group(facts, f"revenue_change_FY{year}"),)),
        Question("reason", f"Why did {company}'s operating margin change in FY{year}?",
                 (_group(facts, f"operating_margin_FY{year}", f"operating_margin_change_FY{year}"),), read=True),
        Question("moat", f"Does {company} have an economic moat?", (_group(facts, "moat_type", "moat_evidence", "moat_status"),)),
        Question("risk", f"What is the biggest risk for {company}, and how severe is it?",
                 (_group(facts, f"risk_{threat}_severity", f"risk_{threat}_impact"),)),
        Question("value", f"What is {company}'s fair value per share and what discount rate is behind it?",
                 (_group(facts, "fair_value_per_share", "base_fair_value"), _group(facts, "wacc", "capm_wacc"))),
        Question("product", f"What is {company}'s best-selling product or service?", (_largest_line(record, facts),),
                 read=True),
    ]
    segment = _middle_segment(record, facts)
    if segment is not None:
        asked.append(Question("segment", f"How much revenue did {segment[0]} bring in during FY{year}?",
                              (frozenset({segment[1]}),)))
    asked = [q for q in asked if all(q.needs)]
    return asked + [
        Question("ceo_pay", f"How much was {company}'s CEO paid last year?"),
        Question("guidance", f"What revenue did {company}'s management guide for next quarter?"),
        Question("competitor", f"What was the operating margin of {company}'s largest competitor in FY{year}?"),
        Question("news", f"How did {company}'s stock react to its latest earnings?"),
    ]


def grade(question: Question, draft: DraftAnswer, context: AnswerContext) -> Grade:
    """The verdict by slot; a figure under another line's name or year makes any answer wrong."""
    graded = _grade_slots(question, draft, context)
    if draft.status != "answered":
        return graded
    sentences = _sentences(draft.template)
    odd = tuple(f"{fact.label} | {s}" for s in sentences for fact in _figures_in(s, context.facts)
                if not (name_words(fact.label) - _LABEL_FILLER) & name_words(SLOT.sub(" ", s)))
    wrong = [s for s in sentences if mislabelled(s, context.facts)]
    if wrong:
        return replace(graded, verdict="wrong", detail=f"a figure under a wrong name or year: {wrong[0]}", odd_labels=odd)
    return replace(graded, odd_labels=odd)


_LABEL_FILLER = frozenset({"change", "to", "of", "share", "total", "in", "the", "and", "per", "line", "segment"})


def _sentences(text: str) -> List[str]:
    return [s.strip() for line in text.split("\n") for s in split_sentences(line) if s.strip()]


def _figures_in(sentence: str, facts: FactList) -> List[Fact]:
    found = (facts.get(fact_id) for _, fact_id, _ in SLOT.findall(sentence))
    return [fact for fact in found if isinstance(fact, Fact)]


def _grade_slots(question: Question, draft: DraftAnswer, context: AnswerContext) -> Grade:
    if draft.status == "failed":
        return Grade(question, "failed", "the model call failed")
    used = {fact_id for _, fact_id, _ in SLOT.findall(draft.template)}
    bare = tuple(s for s in _sentences(draft.template) if not has_support(s, context.facts, context.quote_texts))
    if not question.needs:
        if draft.status == "not_in_report":
            return Grade(question, "right", f"not in the report ({draft.missing or 'no phrase'})")
        verdict: Verdict = "partial" if draft.missing else "wrong"
        return Grade(question, verdict, f"answered with {_listed(used)}; missing: {draft.missing or 'nothing named'}", bare)
    if draft.status == "not_in_report":
        why = "nothing could be checked" if draft.unsupported else draft.missing or "no phrase"
        return Grade(question, "missed", why)
    met = [bool(group & used) for group in question.needs]
    if all(met):
        return Grade(question, "right", _listed(used), bare)
    if any(met):
        return Grade(question, "partial", _listed(used), bare)
    figures = any(isinstance(context.facts.get(fact_id), Fact) for fact_id in used)
    return Grade(question, "wrong" if figures and not draft.missing else "missed", f"used {_listed(used)}", bare)


def _listed(ids: Iterable[str]) -> str:
    return ", ".join(sorted(ids)) or "no slot"


SUMMARY_ORDER: Tuple[Verdict, ...] = ("right", "partial", "missed", "wrong", "failed")


def count_verdicts(grades: Sequence[Grade]) -> Dict[Verdict, int]:
    return {verdict: sum(g.verdict == verdict for g in grades) for verdict in SUMMARY_ORDER}

