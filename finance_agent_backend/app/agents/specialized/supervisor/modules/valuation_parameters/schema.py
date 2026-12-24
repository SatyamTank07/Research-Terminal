"""What one message changes about the valuation inputs, and the record the session remembers for one ticker."""

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

SESSION_KEY = "valuation_overrides"
OVERRIDE_FIELDS = ("wacc", "terminal_growth", "beta", "share_price")


@dataclass(frozen=True)
class Step:
    """A change on top of the value the user set earlier; `relative` = a share of it ("20% lower")."""

    amount: float
    relative: bool = False


@dataclass(frozen=True)
class InputReading:
    """The changes code could confirm in the message (rates as decimals), not yet range-checked.

    `unread`: inputs the user did change, but to a value that could not be confirmed ("a higher WACC").
    """

    values: Mapping[str, float] = field(default_factory=dict)
    steps: Mapping[str, Step] = field(default_factory=dict)
    cleared: FrozenSet[str] = frozenset()
    unread: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ValuationParameters:
    """The record to apply and remember ({"ticker", ...values} or empty), the warnings about refused values, the
    carry-over note, and the inputs that were changed to something we could not read."""

    overrides: Dict[str, Any]
    notes: Tuple[str, ...] = ()
    carry_note: Optional[str] = None
    unread: Tuple[str, ...] = ()
