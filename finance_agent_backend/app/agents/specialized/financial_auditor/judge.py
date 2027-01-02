"""The agent's judge step: what the one judge call reads, what it proposes and how its reply is read.

The judge reads the target filing's statements, the footnote tables and the baseline audit, and proposes input
corrections (statement_integrity), one-off adjustments (earnings_normalization) and restatement notes. When the filing has
tags, code lists the amounts that may be one-offs and the judge only says in which years each of them is one; amount,
year and source stay the filing's. Each module's verify screens its own proposals; this file renders the prompt and reads
the reply. A malformed item is dropped and counted, never fatal.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor.context import BOUGHT_FIELDS, STATEMENT_TYPES, ExtractionResult
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment, OneOffCandidate
from app.agents.specialized.financial_auditor.modules.statement_integrity import (
    InputCorrection,
    StatementIntegrity,
    summarize_for_judge,
)


@dataclass(frozen=True)
class JudgeEvidence:
    """The tables the judge reads, each as {chunk_id, text, statement or title}."""

    statements: List[Dict[str, Any]] = field(default_factory=list)
    footnotes: List[Dict[str, Any]] = field(default_factory=list)
    raw_text: Dict[str, str] = field(default_factory=dict)

    @property
    def pool(self) -> Dict[str, str]:
        """chunk id -> every text of that chunk the judge was shown (a cited figure must be printed there)."""
        pool: Dict[str, str] = {}
        for table in [*self.statements, *self.footnotes]:
            cid = table["chunk_id"]
            pool[cid] = "\n".join(t for t in (table["text"], self.raw_text.get(cid)) if t)
        return pool


def target_statement_tables(tables: Dict[str, List[Dict[str, Any]]], fiscal_year: int) -> Dict[str, Dict[str, Any]]:
    """Per statement, the fetched table of the target filing (else the newest fetched one)."""
    picked: Dict[str, Dict[str, Any]] = {}
    for statement in STATEMENT_TYPES:
        items = [t for t in tables.get(statement) or [] if t.get("chunk_id")]
        if items:
            picked[statement] = next((t for t in items if t.get("fiscal_year") == fiscal_year), items[0])
    return picked


def gather_judge_evidence(
    tables: Dict[str, List[Dict[str, Any]]],
    fiscal_year: int,
    extraction: Optional[ExtractionResult],
    footnotes: Sequence[Dict[str, Any]],
) -> JudgeEvidence:
    """The target filing's statements (the clean parsed table when there is one) and the footnote tables."""
    statements, raw_text = [], {}
    for statement, table in target_statement_tables(tables, fiscal_year).items():
        clean = extraction.clean_tables.get(statement) if extraction is not None else None
        statements.append({"statement": statement, "chunk_id": table["chunk_id"],
                           "text": clean or table.get("table_markdown") or ""})
        raw_text[table["chunk_id"]] = table.get("table_markdown") or ""
    notes = [
        {"chunk_id": t["chunk_id"], "title": t.get("sub_section") or t.get("item") or "Footnote",
         "text": t.get("table_markdown") or ""}
        for t in footnotes if t.get("chunk_id")
    ]
    return JudgeEvidence(statements=statements, footnotes=notes, raw_text=raw_text)


def render_judge_prompt(
    *,
    ticker: str,
    fiscal_year: int,
    audit_years: List[int],
    available_fiscal_years: Optional[List[int]],
    inputs: Dict[str, Any],
    baseline: Dict[str, Any],
    extraction: ExtractionResult,
    integrity: StatementIntegrity,
    evidence: JudgeEvidence,
    candidates: Optional[Sequence[OneOffCandidate]] = None,
    profit: Optional[Mapping[int, Optional[float]]] = None,
) -> str:
    """`candidates` is None when the filing gives no list: the judge then looks for one-offs itself. The findings and
    what only they read are left out: code alone decides them, and the question must not change with their rules."""
    shown_inputs = {**inputs, "annual_financials": [
        {name: value for name, value in record.items() if name not in BOUGHT_FIELDS} for record in inputs["annual_financials"]]}
    return render_prompt(
        "financial_auditor", "prompt_financial_auditor_query.j2",
        ticker=ticker,
        fiscal_year=fiscal_year,
        audit_years=audit_years,
        available_years_str=", ".join(map(str, sorted(available_fiscal_years))) if available_fiscal_years else None,
        extraction_json=json.dumps(summarize_for_judge(extraction, integrity), default=str),
        inputs_json=json.dumps(shown_inputs, default=str),
        baseline_json=json.dumps({k: v for k, v in baseline.items() if k != "forensic_findings"}, default=str),
        statements=evidence.statements,
        footnotes=evidence.footnotes,
        candidates=None if candidates is None else [_describe_candidate(one, profit or {}) for one in candidates],
    )


def _describe_candidate(candidate: OneOffCandidate, profit: Mapping[int, Optional[float]]) -> str:
    """One row of the list: every measured year side by side, so that a yearly cost shows as one, then the filing's notes."""
    amounts = []
    for year, base in sorted(profit.items(), reverse=True):
        found = candidate.years.get(year)
        if base:
            amounts.append(f"FY{year} {found.amount:,.1f} ({found.amount / abs(base):.0%} of profit)" if found else f"FY{year} -")
    held = f" | part of {candidate.part_of}" if candidate.part_of else ""
    notes = "".join(f"\n    note: {note}" for note in candidate.notes)
    return f"{candidate.id} | {candidate.label} | tag: {candidate.kind} | {' | '.join(amounts)}{held}{notes}"


@dataclass(frozen=True)
class AuditProposal:
    corrections: List[InputCorrection] = field(default_factory=list)
    adjustments: List[NormalizationAdjustment] = field(default_factory=list)
    restatement_notes: List[str] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    malformed: int = 0
    malformed_adjustments: int = 0  # of these, the one-offs
    unanswered: int = 0  # listed amounts the judge said nothing about


def _read_items(raw: Any, model: Any) -> Tuple[List[Any], int]:
    items, malformed = [], 0
    for item in raw if isinstance(raw, list) else []:
        try:
            items.append(model.model_validate(item))
        except ValidationError:
            malformed += 1
    return items, malformed


def _without_hints(item: Any) -> Any:
    """A proposed one-off without the judge's own direction and place where those are unreadable: both are read from the
    filing later, so a bad value there must not cost the item. The direction is only a stand-in until then."""
    if not isinstance(item, dict):
        return item
    kept = {name: value for name, value in item.items() if name not in ("direction", "affects", "basis")}
    if item.get("affects") in ("operating_income", "net_income"):
        kept["affects"] = item["affects"]
    known = item.get("direction") in ("inflated_reported_earnings", "depressed_reported_earnings")
    return {**kept, "direction": item["direction"] if known else "depressed_reported_earnings"}


def _read_answers(raw: Any, candidates: Sequence[OneOffCandidate]) -> Tuple[List[NormalizationAdjustment], int, int]:
    """The listed amounts the judge calls one-offs, the unreadable answers and the rows without an answer. Of a row and
    a row that holds it, or may hold it, only the larger one is taken out in a year, else the amount would come off twice.
    A net cash flow row gives way to an event that it offsets: the event is the one the filing explains."""
    rows = {one.id: one for one in candidates}
    chosen: Dict[Tuple[str, int], str] = {}
    answered: Set[str] = set()
    malformed = 0
    for answer in raw if isinstance(raw, list) else []:
        row = rows.get(str(answer.get("id"))) if isinstance(answer, dict) else None
        years = answer.get("one_off_years") if row else None
        if row is None or not isinstance(years, list):
            malformed += 1
            continue
        answered.add(row.id)
        named = [year for year in row.years if str(year) in map(str, years)]
        malformed += int(len(named) < len(set(map(str, years))))  # a year the row gives no amount for
        chosen.update({(row.id, year): str(answer.get("reason") or "").strip() for year in named})
    netted = {(row_id, year) for row_id, year in chosen
              if any((event, year) in chosen and rows[event].years[year].amount > rows[row_id].years[year].amount
                     for event in rows[row_id].nets)}
    chosen = {key: reason for key, reason in chosen.items() if key not in netted}
    adjustments = []
    for (row_id, year), reason in chosen.items():
        if any((holder, year) in chosen for holder in _all_holders(row_id, rows)):
            continue
        row = rows[row_id]
        adjustments.append(NormalizationAdjustment(
            fiscal_year=year, label=row.label, amount=row.years[year].amount, source_chunk_id=row.years[year].chunk_id,
            direction="depressed_reported_earnings", rationale=reason or None, listed=True))  # the direction is a stand-in
    return adjustments, malformed + int(bool(raw) and not isinstance(raw, list)), len(rows.keys() - answered)


def _all_holders(row_id: str, rows: Mapping[str, OneOffCandidate]) -> Set[str]:
    found: Set[str] = set()
    waiting = [row_id]
    while waiting:
        row = rows[waiting.pop()]
        new = {row.part_of, *row.may_be_in} - {None, row_id} - found
        found |= new
        waiting += new
    return found


def _is_listed(item: NormalizationAdjustment, candidates: Sequence[OneOffCandidate]) -> bool:
    return any(abs(found.amount - item.amount) <= 0.001 * item.amount
               for one in candidates if (found := one.years.get(item.fiscal_year)))


def read_audit_proposal(raw: Dict[str, Any], candidates: Optional[Sequence[OneOffCandidate]] = None) -> AuditProposal:
    """The judge's corrections, one-off adjustments, restatement notes and citations; missing keys read as none.
    A proposal that repeats a listed amount is dropped: the answer to the list decides."""
    corrections, bad_corrections = _read_items(raw.get("corrections"), InputCorrection)
    one_offs = raw.get("normalization_adjustments")
    adjustments, bad_adjustments = _read_items(
        [_without_hints(item) for item in one_offs] if isinstance(one_offs, list) else None, NormalizationAdjustment)
    bad_adjustments += int(bool(one_offs) and not isinstance(one_offs, list))
    unanswered = 0
    if candidates is not None:
        listed, bad_answers, unanswered = _read_answers(raw.get("one_off_answers"), candidates)
        adjustments = [*listed, *(item for item in adjustments if not _is_listed(item, candidates))]
        bad_adjustments += bad_answers
    notes = raw.get("restatement_notes")
    citations = raw.get("citations")
    return AuditProposal(
        corrections=corrections,
        adjustments=adjustments,
        restatement_notes=[n.strip() for n in notes if isinstance(n, str) and n.strip()] if isinstance(notes, list) else [],
        citations=[c for c in citations if isinstance(c, dict) and c.get("chunk_id")] if isinstance(citations, list) else [],
        malformed=bad_corrections + bad_adjustments,
        malformed_adjustments=bad_adjustments,
        unanswered=unanswered,
    )
