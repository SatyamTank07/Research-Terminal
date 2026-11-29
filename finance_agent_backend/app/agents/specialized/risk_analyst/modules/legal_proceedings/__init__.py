"""Which lawsuits and investigations are already pending?"""

from app.agents.specialized.risk_analyst.modules.legal_proceedings.gather import (
    gather_legal_proceedings,
    is_legal_note_chunk,
    litigation_score,
)
from app.agents.specialized.risk_analyst.modules.legal_proceedings.schema import LegalProceedings, LegalSource

__all__ = [
    "LegalProceedings",
    "LegalSource",
    "gather_legal_proceedings",
    "is_legal_note_chunk",
    "litigation_score",
]
