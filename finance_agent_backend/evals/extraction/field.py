"""One extracted field and how the SEC answer key files it."""

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class FieldKind(Enum):
    """How a number is measured. Balance-sheet (point-in-time) fields arrive with their matcher."""

    PERIOD = "period"  # accumulates over the fiscal year (income statement, cash flow)


@dataclass(frozen=True)
class XbrlField:
    """`name` is the Financial Auditor's extraction key; the first of `tags` with a fact is the answer."""

    name: str
    kind: FieldKind
    tags: Tuple[str, ...]
    definition: str
