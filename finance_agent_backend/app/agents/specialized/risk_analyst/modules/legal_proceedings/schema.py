"""The legal-proceedings passages the judge reads next to Item 1A."""

from typing import List, Literal

from pydantic import BaseModel, Field

from app.agents.shared.filing.narrative_search import NarrativeChunkResult

LegalSource = Literal["item_3", "legal_note", "none"]


class LegalProceedings(BaseModel):
    """Where the filing's pending matters were read from, and the whole chunks the judge sees."""

    source: LegalSource = "none"
    chunks: List[NarrativeChunkResult] = Field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(len(c.content) for c in self.chunks)
