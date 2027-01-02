"""Which lawsuits and investigations are already pending? Item 3 when it describes them itself; otherwise the
legal-proceedings note of the financial statements it points to ("see Note 13"), found by litigation-term density."""

import re
from typing import List, Sequence

from app.agents.shared.filing.narrative_search import NarrativeChunkResult
from app.agents.specialized.risk_analyst.modules.legal_proceedings.schema import LegalProceedings
from app.agents.specialized.risk_analyst.modules.legal_proceedings.thresholds import (
    ITEM3_MIN_CHARS,
    LEGAL_CHAR_BUDGET,
    NOTE_MIN_TERM_HITS,
    NOTE_MIN_TERMS_PER_1K_CHARS,
)

LITIGATION_TERMS = re.compile(
    r"\blawsuits?\b|\blitigation\b|\bclass\s+actions?\b|\bplaintiffs?\b|\bcomplaints?\b|\bcourts?\b|\bjury\b"
    r"|\balleg\w*|\bproceedings?\b|\bantitrust\b|\binjunct\w*|\bsettle\w*|\bdamages\b",
    re.IGNORECASE,
)


def litigation_score(text: str) -> int:
    """Number of litigation terms in `text`."""
    return len(LITIGATION_TERMS.findall(text or ""))


def is_legal_note_chunk(chunk: NarrativeChunkResult) -> bool:
    """A statement-note chunk about litigation: enough litigation terms, densely enough to be the note itself
    rather than a passing mention (an accrual policy, a tax note)."""
    hits = litigation_score(chunk.content)
    return hits >= NOTE_MIN_TERM_HITS and hits * 1000 / max(len(chunk.content), 1) >= NOTE_MIN_TERMS_PER_1K_CHARS


def _within_budget(chunks: Sequence[NarrativeChunkResult]) -> List[NarrativeChunkResult]:
    """The highest-scoring whole chunks that fit the budget, back in filing order."""
    kept: List[NarrativeChunkResult] = []
    used = 0
    for chunk in sorted(chunks, key=lambda c: -litigation_score(c.content)):
        if used + len(chunk.content) > LEGAL_CHAR_BUDGET:
            continue
        kept.append(chunk)
        used += len(chunk.content)
    return sorted(kept, key=lambda c: c.chunk_index)


def gather_legal_proceedings(
    item3: Sequence[NarrativeChunkResult], statement_notes: Sequence[NarrativeChunkResult]
) -> LegalProceedings:
    """Item 3 when it has substance; else the legal-note chunks among the statement notes (Item 8 / Item 15); else
    a short Item 3 as it stands (e.g. "not party to any material proceedings"); else nothing."""
    if sum(len(c.content) for c in item3) >= ITEM3_MIN_CHARS:
        return LegalProceedings(source="item_3", chunks=_within_budget(item3))
    notes = [c for c in statement_notes if is_legal_note_chunk(c)]
    if notes:
        return LegalProceedings(source="legal_note", chunks=_within_budget(notes))
    if item3:
        return LegalProceedings(source="item_3", chunks=list(item3))
    return LegalProceedings()
