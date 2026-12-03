"""One extracted field, how the SEC answer key files it, and the SEC facts an answer is built from."""

from dataclasses import dataclass, field as dataclass_field
from enum import Enum
from typing import Callable, Optional, Tuple


class FieldKind(Enum):
    """How a number is measured, which decides both the SEC facts that match and where our value lives."""

    PERIOD = "period"  # accumulates over the fiscal year (income statement, cash flow)
    POINT_IN_TIME = "point_in_time"  # a balance on the fiscal year-end date (balance sheet)


@dataclass(frozen=True)
class SecFact:
    """One tagged SEC number in millions of its unit ($ or shares) and the filing it came from."""

    tag: str
    value: float
    accession: Optional[str]
    filed: Optional[str]


@dataclass(frozen=True)
class SecAnswer:
    """The answer-key value and the facts it adds up: (+1 or -1, fact) per term.

    `note` explains an answer no fact adds up to, such as 0 for a filer that tags no such balance.
    """

    value: float
    terms: Tuple[Tuple[int, SecFact], ...]
    note: str = ""


# A recipe builds an answer from the company's facts; it gets a lookup returning one tag's fact (or None).
FactLookup = Callable[[str], Optional[SecFact]]
Recipe = Callable[[FactLookup], Optional[SecAnswer]]


@dataclass(frozen=True)
class XbrlField:
    """A field graded against the SEC.

    `tags`: the first tag with a fact is the answer. `recipe`: for a field no single tag holds (total debt),
    it builds the answer from several tags instead. `our_keys`: the Financial Auditor's extraction keys that
    add up to our value (default: the field's own name). `unit`: the SEC unit the facts are filed in ("USD", or
    "shares" for share counts); both sides are compared in millions of it. `absent_means_zero`: a balance most filers do not
    have (noncontrolling interests), so no extracted line means 0 rather than "not extracted".
    """

    name: str
    kind: FieldKind
    definition: str
    tags: Tuple[str, ...] = ()
    recipe: Optional[Recipe] = None
    our_keys: Tuple[str, ...] = dataclass_field(default=())
    unit: str = "USD"
    absent_means_zero: bool = False

    def our_value(self, extracted: dict) -> Optional[float]:
        """Our value in millions: the sum of the extraction keys found; none found is None (or 0)."""
        values = [extracted[key] for key in (self.our_keys or (self.name,)) if extracted.get(key) is not None]
        if values:
            return sum(values)
        return 0.0 if self.absent_means_zero else None
