"""The agent's judge step: what the one judge call proposes and how its reply is read.

The judge reads the statements, the footnote tables and the baseline audit, and proposes input corrections
(statement_integrity), one-off adjustments (earnings_normalization) and restatement notes. Each module's verify
screens its own proposals; this file only reads the reply. A malformed item is dropped and counted, never fatal.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from pydantic import ValidationError

from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from app.agents.specialized.financial_auditor.modules.statement_integrity import InputCorrection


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


def read_audit_proposal(raw: Dict[str, Any]) -> AuditProposal:
    """The judge's corrections, one-off adjustments, restatement notes and citations; missing keys read as none."""
    corrections, bad_corrections = _read_items(raw.get("corrections"), InputCorrection)
    adjustments, bad_adjustments = _read_items(raw.get("normalization_adjustments"), NormalizationAdjustment)
    notes = raw.get("restatement_notes")
    citations = raw.get("citations")
    return AuditProposal(
        corrections=corrections,
        adjustments=adjustments,
        restatement_notes=[n.strip() for n in notes if isinstance(n, str) and n.strip()] if isinstance(notes, list) else [],
        citations=[c for c in citations if isinstance(c, dict) and c.get("chunk_id")] if isinstance(citations, list) else [],
        malformed=bad_corrections + bad_adjustments,
    )
