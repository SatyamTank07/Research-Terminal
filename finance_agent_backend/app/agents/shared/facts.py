"""Facts the model may cite in prose, as slots that code fills.

A model never types a figure. It writes a slot such as `{operating_income_FY2025}`; code checks every slot names a
known fact, fills it with the fact's formatted value, and drops any sentence holding a figure outside a slot, unless
that figure sits inside a quoted phrase that matches a filing chunk the prompt showed. So a figure can only reach
the report from the row and period it belongs to.

This module only shapes and formats facts; each agent decides which facts it offers (its own `facts.py`).
"""

import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, Hashable, Iterable, List, Literal, Optional, Sequence

from app.agents.shared.figures import contains_figure
from app.agents.shared.quotes import match_quote

Unit = Literal["usd_m", "pct", "bps", "x", "usd_per_share", "shares_m", "days", "number"]

SLOT = re.compile(r"(\$?)\{([A-Za-z0-9_]+)\}(%?)")
_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"“(\[{])")
_LINE_PREFIX = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)")
_SAME_VALUE = 1e-9


@dataclass(frozen=True)
class Fact:
    """One citable figure. Percent facts hold percentage points (31.2 means 31.2%); money is in $ millions."""

    id: str
    label: str
    value: float
    unit: Unit
    period: Optional[int] = None
    source: Optional[Hashable] = None  # where the figure comes from, for its citation; None = computed, no source


def period_id(line: str, fiscal_year: int) -> str:
    return f"{line}_FY{fiscal_year}"


def change_id(line: str, fiscal_year: int) -> str:
    return f"{line}_change_FY{fiscal_year}"


class FactList:
    """An ordered set of facts by id. Missing or non-finite values are never added, so they cannot be cited."""

    def __init__(self, facts: Iterable[Fact] = ()):
        self._facts: Dict[str, Fact] = {}
        for fact in facts:
            self._put(fact)

    def __contains__(self, fact_id: str) -> bool:
        return fact_id in self._facts

    def __iter__(self):
        return iter(self._facts.values())

    def __len__(self) -> int:
        return len(self._facts)

    def get(self, fact_id: str) -> Optional[Fact]:
        return self._facts.get(fact_id)

    def add(
        self, fact_id: str, label: str, value: Optional[float], unit: Unit,
        period: Optional[int] = None, source: Optional[Hashable] = None,
    ) -> None:
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return
        self._put(Fact(fact_id, label, float(value), unit, period, source))

    def add_period(
        self, line: str, label: str, fiscal_year: int, value: Optional[float], unit: Unit,
        source: Optional[Hashable] = None,
    ) -> None:
        self.add(period_id(line, fiscal_year), f"{label}, FY{fiscal_year}", value, unit, fiscal_year, source)

    def add_change(self, line: str, label: str, fiscal_year: int, prior_year: int) -> None:
        """The change of `line` from `prior_year` to `fiscal_year`: bps for a percent line, % for any other line.
        Nothing is added when either year is missing or a non-percent base is zero."""
        now, before = self.get(period_id(line, fiscal_year)), self.get(period_id(line, prior_year))
        if now is None or before is None:
            return
        if now.unit == "pct":
            self.add(change_id(line, fiscal_year), f"{label}, change FY{prior_year} to FY{fiscal_year}",
                     (now.value - before.value) * 100, "bps", fiscal_year)
        elif before.value != 0:
            self.add(change_id(line, fiscal_year), f"{label}, % change FY{prior_year} to FY{fiscal_year}",
                     (now.value - before.value) / abs(before.value) * 100, "pct", fiscal_year)

    def _put(self, fact: Fact) -> None:
        held = self._facts.get(fact.id)
        if held is not None and (held.unit != fact.unit or abs(held.value - fact.value) > _SAME_VALUE * max(1.0, abs(held.value))):
            raise ValueError(f"Fact {fact.id!r} has two values: {held.value} {held.unit} and {fact.value} {fact.unit}")
        self._facts.setdefault(fact.id, fact)


def merge_facts(*lists: Optional[FactList]) -> FactList:
    """One list from several agents' lists; an id with two different values raises."""
    return FactList(fact for facts in lists if facts is not None for fact in facts)


def format_fact(fact: Fact) -> str:
    v, unit = fact.value, fact.unit
    if unit == "usd_m":
        return _money(v)
    if unit == "pct":
        return f"{v:.1f}%"
    if unit == "bps":
        return f"{v:+,.0f} bps"
    if unit == "x":
        return f"{v:.1f}x"
    if unit == "usd_per_share":
        return f"-${-v:,.2f}" if v < 0 else f"${v:,.2f}"
    if unit == "shares_m":
        return f"{v:,.0f}M"
    if unit == "days":
        return f"{v:,.1f}"
    return f"{v:,.2f}"


def _money(v: float) -> str:
    sign, a = ("-" if v < 0 else ""), abs(v)
    if a >= 1_000_000:
        return f"{sign}${a / 1_000_000:.1f}T"
    if a >= 1_000:
        return f"{sign}${a / 1_000:.1f}B"
    return f"{sign}${a:,.1f}M" if a < 100 else f"{sign}${a:,.0f}M"


def render_fact_block(facts: FactList) -> str:
    """The facts as prompt lines `{id}: label = value`, so the model sees each value and the exact slot to write."""
    return "\n".join(f"{{{f.id}}}: {f.label} = {format_fact(f)}" for f in facts)


@dataclass(frozen=True)
class SlotResult:
    text: str  # slots filled with formatted values
    template: str  # the kept sentences in slot form (for a later writer's context)
    dropped: int  # sentences removed for an unknown slot or a figure outside a slot


def screen_and_fill(text: Optional[str], facts: FactList, quote_sources: Sequence[str] = ()) -> SlotResult:
    """Keeps a sentence only if every slot names a known fact and every figure outside a slot sits inside a quoted
    phrase matching one of `quote_sources`; then fills the slots. Bullets and line structure are kept."""
    if not text or not text.strip():
        return SlotResult("", "", 0)
    filled_lines: List[str] = []
    template_lines: List[str] = []
    dropped = 0
    for line in text.strip().split("\n"):
        prefix = _LINE_PREFIX.match(line).group(1)
        body = line[len(prefix):]
        kept = []
        for sentence in _SENTENCE_BOUNDARY.split(body):
            if _sentence_passes(sentence, facts, quote_sources):
                kept.append(sentence)
            else:
                dropped += 1
        if kept:
            template = prefix + " ".join(kept)
            template_lines.append(template)
            filled_lines.append(fill_slots(template, facts))
        elif not body.strip():
            template_lines.append(line)
            filled_lines.append(line)
    return SlotResult("\n".join(filled_lines).strip(), "\n".join(template_lines).strip(), dropped)


def fill_slots(text: str, facts: FactList, after: Optional[Callable[[Fact], str]] = None) -> str:
    """Replaces every known slot with its formatted value; a "$" before or "%" after a slot is not doubled.
    `after(fact)`, when given, is appended to each value (a citation marker for the fact's own source)."""

    def _fill(match: re.Match) -> str:
        dollar, fact_id, percent = match.groups()
        fact = facts.get(fact_id)
        if fact is None:
            return match.group(0)
        value = format_fact(fact)
        if dollar and "$" not in value:
            value = "$" + value
        if percent and "%" not in value:
            value += "%"
        return value + (after(fact) if after is not None else "")

    return SLOT.sub(_fill, text)


def _sentence_passes(sentence: str, facts: FactList, quote_sources: Sequence[str]) -> bool:
    if any(fact_id not in facts for _, fact_id, _ in SLOT.findall(sentence)):
        return False
    residual = SLOT.sub(" ", sentence)
    for match in _QUOTED.finditer(residual):
        phrase = match.group(1) or match.group(2)
        if contains_figure(phrase) and _quote_matches(phrase, quote_sources):
            residual = residual.replace(match.group(0), " ")
    return not contains_figure(residual)


def _quote_matches(phrase: str, sources: Sequence[str]) -> bool:
    return any(match_quote(phrase, source) is not None for source in sources)


__all__ = [
    "Fact",
    "FactList",
    "SLOT",
    "SlotResult",
    "Unit",
    "change_id",
    "fill_slots",
    "format_fact",
    "merge_facts",
    "period_id",
    "render_fact_block",
    "screen_and_fill",
]
