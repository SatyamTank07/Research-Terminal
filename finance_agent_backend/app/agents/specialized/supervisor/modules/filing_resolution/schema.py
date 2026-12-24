"""The fiscal year a research turn asks for, and the 10-K year the catalog can serve."""

from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, Field


class YearReference(BaseModel):
    """Which year's 10-K a message asks for. The year is copied as typed: code reads it and does the counting."""

    used_for: Literal["which_report", "yardstick", "event", "horizon", "other"]
    counted_from: Literal["typed", "newest", "oldest", "in_use", "today", "none"]
    typed: Optional[str] = Field(None, description="The year exactly as written in the message; null unless `typed`")
    years_back: int = Field(0, description="Years before that point; 0 for the point itself, negative for later")


@dataclass(frozen=True)
class RequestedYear:
    """The year to look up (None = latest) and the note when the user did not name it."""

    year: Optional[int]
    note: Optional[str]


@dataclass(frozen=True)
class FilingChoice:
    """The year the user asked for, the 10-K year used, and whether the latest filing stood in for it."""

    year_requested: Optional[int]
    fiscal_year: int
    year_substituted: bool
