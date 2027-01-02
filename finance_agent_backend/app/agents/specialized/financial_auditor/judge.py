"""The agent's judge step: what the one judge call reads, what it proposes and how its reply is read.

The judge reads the target filing's statements, the footnote tables and the baseline audit, and proposes input
corrections (statement_integrity), one-off adjustments (earnings_normalization) and restatement notes. Each module's
verify screens its own proposals; this file renders the prompt and reads the reply. A malformed item is dropped and
counted, never fatal.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import ValidationError

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor.context import STATEMENT_TYPES, ExtractionResult
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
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
) -> str:
    return render_prompt(
        "financial_auditor", "prompt_financial_auditor_query.j2",
        ticker=ticker,
        fiscal_year=fiscal_year,
        audit_years=audit_years,
        available_years_str=", ".join(map(str, sorted(available_fiscal_years))) if available_fiscal_years else None,
        extraction_json=json.dumps(summarize_for_judge(extraction, integrity), default=str),
        inputs_json=json.dumps(inputs, default=str),
        baseline_json=json.dumps(baseline, default=str),
        statements=evidence.statements,
        footnotes=evidence.footnotes,
    )


@dataclass(frozen=True)
class AuditProposal:
    corrections: List[InputCorrection] = field(default_factory=list)
    adjustments: List[NormalizationAdjustment] = field(default_factory=list)
    restatement_notes: List[str] = field(default_factory=list)
    citations: List[Dict[str, Any]] = field(default_factory=list)
    malformed: int = 0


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


def read_audit_proposal(raw: Dict[str, Any]) -> AuditProposal:
    """The judge's corrections, one-off adjustments, restatement notes and citations; missing keys read as none."""
    corrections, bad_corrections = _read_items(raw.get("corrections"), InputCorrection)
    one_offs = raw.get("normalization_adjustments")
    adjustments, bad_adjustments = _read_items(
        [_without_hints(item) for item in one_offs] if isinstance(one_offs, list) else None, NormalizationAdjustment)
    notes = raw.get("restatement_notes")
    citations = raw.get("citations")
    return AuditProposal(
        corrections=corrections,
        adjustments=adjustments,
        restatement_notes=[n.strip() for n in notes if isinstance(n, str) and n.strip()] if isinstance(notes, list) else [],
        citations=[c for c in citations if isinstance(c, dict) and c.get("chunk_id")] if isinstance(citations, list) else [],
        malformed=bad_corrections + bad_adjustments,
    )
