"""How much of a model-written text the screens removed, and why, counted before the repair call.

The repair call hides how often the model breaks the rules, so every sentence is counted on its first check; `lost`
says how many of the removed ones did not come back. The counts travel on each writer's output.
"""

from typing import Iterable, Literal

from pydantic import BaseModel, Field

RemovalCause = Literal["known_figures", "invented_figures", "unknown_slots", "other"]


class ProseCounts(BaseModel):
    """Sentences one writer's model wrote, and those its screens removed, by cause."""

    sentences: int = Field(0, description="Sentences the model wrote")
    known_figures: int = Field(0, description="Removed: typed a figure that is a fact of the run or stands in what the model was shown")
    invented_figures: int = Field(0, description="Removed: typed a figure found in neither")
    unknown_slots: int = Field(0, description="Removed: named a slot that does not exist")
    other: int = Field(0, description="Removed for another reason, such as a unit written after a slot")
    baseless_claims: int = Field(0, description=
        "Removed or cut short: a claim with nothing behind it (a report date, a change without a prior year, a figure that was "
        "not read, a verdict on a moat that was not confirmed)")
    lost: int = Field(0, description="Removed sentences that no repair brought back")

    @property
    def removed(self) -> int:
        return self.known_figures + self.invented_figures + self.unknown_slots + self.other + self.baseless_claims

    @property
    def invented(self) -> int:
        """Sentences resting on something that does not exist; a right figure typed by hand only breaks the format."""
        return self.invented_figures + self.unknown_slots


def add_counts(counts: Iterable[ProseCounts]) -> ProseCounts:
    total = ProseCounts()
    for one in counts:
        total = ProseCounts(**{name: getattr(total, name) + getattr(one, name) for name in ProseCounts.model_fields})
    return total


__all__ = ["ProseCounts", "RemovalCause", "add_counts"]
