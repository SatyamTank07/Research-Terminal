"""What the session remembers of a research turn's filing (modules cannot import context.FilingRecord), and of a
valuation waiting for a number."""

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class SessionFiling:
    ticker: str
    company_name: str
    fiscal_year: int
    available_fiscal_years: List[int]


@dataclass(frozen=True)
class PendingInput:
    """The valuation we asked a number for: which inputs, and the company and year it was meant for."""

    inputs: Tuple[str, ...]
    report: str
    ticker: Optional[str]
    year: Optional[int]
