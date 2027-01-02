"""Deterministic guard that keeps model-written prose tied to verified figures.

Every number in a sentence must match (within its own rounding precision) a number present in the
verified context the model was given; sentences citing anything else are removed. Scale words are
reconciled with the $-millions convention used across the pipeline ("$716.9 billion" == 716,924).
Small integers (counts, "5-year", item numbers) and calendar years are not treated as figures.

The same matcher attributes verified figures to their sources: `build_figure_index` records which source
each known figure came from, and `annotate_sentences` appends a citation marker to each sentence.
"""

import bisect
import re
from dataclasses import dataclass
from typing import Callable, Generic, Hashable, Iterable, List, Optional, Tuple, TypeVar

_FIGURE = re.compile(
    r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*"
    r"(%|x\b|bps\b|basis\s+points?\b|pp\b|percent(?:age\s+points?)?\b|per\s+cent\b|times\b|"
    r"trillion\b|billion\b|million\b|thousand\b|[TBMK]\b)?",
    re.IGNORECASE,
)
# A figure spelled in words ("eight percent", "twenty-five basis points", "three times").
_WORD_FIGURE = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)(?:[- ][a-z]+)?\s+"
    r"(?:percent(?:age\s+points?)?|per\s+cent|basis\s+points?|times\s+(?:earnings|sales|revenue|ebitda|book))\b",
    re.IGNORECASE,
)
# A bare number that is part of a name, not a figure: "S&P 500", "ASC 606", "Section 382", "Microsoft 365",
# "F-150", "Nasdaq-100", "401(k)". The word before it is capitalized (and is not an ordinary sentence opener), or
# a hyphen joins it to letters, or "(letter)" follows it.
_NAME_BEFORE = re.compile(r"(?:\b([A-Z][A-Za-z&.]*)\s|[A-Za-z]-)$")
_NAME_AFTER = re.compile(r"^\([a-z]\)")
_ORDINARY_OPENERS = frozenset(
    "A An The In On At Of By For From To With About Over Under Nearly Approximately Around Roughly Some Only Its "
    "Our We It This That These Those All Each Every Up Down Almost Just Since Until After Before During And But Or "
    "Was Were Is Are Of FY Q Revenue Revenues Sales Income Earnings Margin Margins Cash Debt Capex CapEx EBITDA EBIT "
    "EPS FCF NOPAT ROIC Assets Liabilities Equity Shares Employees Stores Customers Units".split()
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"(\[])")
_LINE_PREFIX = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)")
_SCALE_TO_MILLIONS = {"trillion": 1e6, "t": 1e6, "billion": 1e3, "b": 1e3, "million": 1.0, "m": 1.0, "thousand": 1e-3, "k": 1e-3}
RELATIVE_TOLERANCE = 0.002
SMALL_INTEGER_MAX = 31


def _unit(raw: Optional[str]) -> str:
    """The unit in one spelling: "percent" / "per cent" -> "%", "basis points" -> "bps", "times" -> "x"."""
    unit = " ".join((raw or "").lower().split())
    if unit.startswith("percentage point"):
        return "pp"
    if unit in ("percent", "per cent"):
        return "%"
    if unit.startswith("basis point"):
        return "bps"
    return "x" if unit == "times" else unit


def _parse(match: re.Match) -> Tuple[float, int, str, bool]:
    whole, frac, unit = match.group(1), match.group(2) or "", _unit(match.group(3))
    value = float(whole.replace(",", "") + frac)
    decimals = len(frac) - 1 if frac else 0
    return value, decimals, unit, match.group(0).startswith("$")


def collect_known_figures(context: str) -> List[float]:
    """Sorted absolute values of every number in the verified context, in $ millions when a scale word is given."""
    known = set()
    for match in _FIGURE.finditer(context or ""):
        value, _, unit, _ = _parse(match)
        known.add(value * _SCALE_TO_MILLIONS.get(unit, 1.0))
    return sorted(known)


def _is_figure(value: float, decimals: int, unit: str, dollar: bool, grouped: bool = False) -> bool:
    if unit or dollar or decimals:
        return True
    if 1900 <= value <= 2100 and not grouped:  # "2,050 stores" is a count, not a year
        return False
    return value > SMALL_INTEGER_MAX


def _is_name_part(text: str, match: re.Match) -> bool:
    """A bare whole number (no "$", unit, decimals or thousands comma) that belongs to a name."""
    if match.group(0).startswith("$") or match.group(2) or match.group(3) or "," in match.group(1):
        return False
    before = _NAME_BEFORE.search(text[max(0, match.start() - 40):match.start()])
    if before is not None and (before.group(1) is None or before.group(1) not in _ORDINARY_OPENERS):
        return True
    return bool(_NAME_AFTER.match(text[match.end(1):match.end(1) + 3]))


def _figure_match(text: str, match: re.Match) -> bool:
    value, decimals, unit, dollar = _parse(match)
    if not _is_figure(value, decimals, unit, dollar, "," in match.group(1)):
        return False
    return not _is_name_part(text, match)


def _window(value: float, decimals: int, unit: str) -> Tuple[float, float]:
    """Inclusive $-millions interval a figure written with `decimals` precision can stand for."""
    scale = _SCALE_TO_MILLIONS.get(unit, 1.0)
    candidate = value * scale
    tolerance = 0.5 * 10 ** (-decimals) * scale + RELATIVE_TOLERANCE * candidate
    return candidate - tolerance, candidate + tolerance


def _matches(known: List[float], value: float, decimals: int, unit: str) -> bool:
    lo, hi = _window(value, decimals, unit)
    i = bisect.bisect_left(known, lo)
    return i < len(known) and known[i] <= hi


def contains_figure(text: str) -> bool:
    """True if `text` holds a figure: a number with a unit, "$" or decimals, or a bare number that is neither a
    calendar year nor a small count."""
    text = text or ""
    return bool(_WORD_FIGURE.search(text)) or any(_figure_match(text, match) for match in _FIGURE.finditer(text))


def without_figures_of(text: str, printed: str) -> str:
    """`text` without the figures that `printed` holds too, with the same value and unit."""
    known = {_parse(m)[::2] + _parse(m)[3:] for m in _FIGURE.finditer(printed or "")}
    return _FIGURE.sub(lambda m: " " if _parse(m)[::2] + _parse(m)[3:] in known else m.group(0), text)


def states_figure(text: str, shown: str) -> bool:
    """True when a figure typed in `text` is the figure `shown`, within the typed figure's own rounding. A percentage
    never stands for an amount or a multiple."""
    target = _FIGURE.search(shown or "")
    if target is None:
        return False
    value, _, unit, _ = _parse(target)
    amount = value * _SCALE_TO_MILLIONS.get(unit, 1.0)
    for match in _FIGURE.finditer(text or ""):
        typed, decimals, typed_unit, _ = _parse(match)
        lo, hi = _window(typed, decimals, typed_unit)
        if _figure_match(text, match) and _kind(typed_unit) == _kind(unit) and lo <= amount <= hi:
            return True
    return False


def figures_are_known(text: str, shown: Iterable[str]) -> bool:
    """True when every figure typed in `text` stands in one of the `shown` texts, within the typed figure's rounding.
    A figure spelled in words cannot be compared and is never known. A match can be a coincidence of two values."""
    if _WORD_FIGURE.search(text or ""):
        return False
    held = [(_kind(unit), value * _SCALE_TO_MILLIONS.get(unit, 1.0))
            for source in shown for value, _, unit, _ in map(_parse, _FIGURE.finditer(source or ""))]
    for match in _FIGURE.finditer(text or ""):
        if not _figure_match(text, match):
            continue
        value, decimals, unit, _ = _parse(match)
        lo, hi = _window(value, decimals, unit)
        if not any(kind == _kind(unit) and lo <= amount <= hi for kind, amount in held):
            return False
    return True


def _kind(unit: str) -> str:
    return "amount" if not unit or unit in _SCALE_TO_MILLIONS else unit


def sentence_is_verified(sentence: str, known: List[float]) -> bool:
    for match in _FIGURE.finditer(sentence):
        value, decimals, unit, _ = _parse(match)
        if _figure_match(sentence, match) and not _matches(known, value, decimals, unit):
            return False
    return True


def strip_unverified_sentences(text: str, known: List[float]) -> Tuple[str, int]:
    """Removes sentences containing figures absent from `known`; returns the cleaned text and removal count."""
    if not text:
        return text, 0
    removed = 0
    out_lines: List[str] = []
    for line in text.split("\n"):
        prefix = _LINE_PREFIX.match(line).group(1)
        body = line[len(prefix):]
        kept = []
        for sentence in _SENTENCE_BOUNDARY.split(body):
            if sentence_is_verified(sentence, known):
                kept.append(sentence)
            else:
                removed += 1
        if kept:
            out_lines.append(prefix + " ".join(kept))
        elif not body.strip():
            out_lines.append(line)
    return "\n".join(out_lines).strip(), removed


K = TypeVar("K", bound=Optional[Hashable])
_TRAILING_PUNCT = re.compile(r"[.!?]+[\"')\]*_]*\s*$")


@dataclass
class FigureIndex(Generic[K]):
    """Known figures (in $ millions when scaled) with their source and whether they are percentages.

    Lower priority wins. A `None` source marks a known figure that has no filing passage (e.g. WACC,
    terminal growth): it still wins its window, so it blocks accidental matches with unrelated rows.
    """

    values: List[float]
    entries: List[Tuple[float, int, K, bool]]


def build_figure_index(entries: Iterable[Tuple[str, K]]) -> FigureIndex[K]:
    """Indexes every figure in each (text, source) entry; the entry's position is its priority."""
    rows: List[Tuple[float, int, K, bool]] = []
    for priority, (text, key) in enumerate(entries):
        for match in _FIGURE.finditer(text or ""):
            value, _, unit, _ = _parse(match)
            rows.append((value * _SCALE_TO_MILLIONS.get(unit, 1.0), priority, key, unit == "%"))
    rows.sort(key=lambda row: (row[0], row[1]))
    return FigureIndex(values=[row[0] for row in rows], entries=rows)


def attribute_sentence(sentence: str, index: FigureIndex[K], limit: int = 3) -> List[K]:
    """Best (highest-priority) source for each figure in `sentence`, in sentence order, at most `limit`.

    Percentages only match percentage entries and amounts only match amounts; a figure whose best match
    is an unciteable (`None`) entry gets no source.
    """
    found: List[K] = []
    for match in _FIGURE.finditer(sentence):
        value, decimals, unit, dollar = _parse(match)
        if not _is_figure(value, decimals, unit, dollar):
            continue
        lo, hi = _window(value, decimals, unit)
        is_pct = unit == "%"
        window = [
            row for row in index.entries[bisect.bisect_left(index.values, lo):bisect.bisect_right(index.values, hi)]
            if row[3] == is_pct
        ]
        if not window:
            continue
        best = min(window, key=lambda row: row[1])[2]
        if best is not None and best not in found:
            found.append(best)
        if len(found) >= limit:
            break
    return found


def _attach(sentence: str, mark: str) -> str:
    """Places `mark` before the sentence's closing punctuation (and any closing emphasis/quotes)."""
    m = _TRAILING_PUNCT.search(sentence)
    if m:
        return sentence[:m.start()] + mark + sentence[m.start():]
    return sentence.rstrip() + mark


def annotate_sentences(text: str, index: FigureIndex[K], render: Callable[[List[K]], str]) -> str:
    """Appends `render(sources)` to every sentence whose figures are attributable; other text is unchanged."""
    if not text:
        return text
    out_lines: List[str] = []
    for line in text.split("\n"):
        prefix = _LINE_PREFIX.match(line).group(1)
        body = line[len(prefix):]
        sentences = []
        for sentence in _SENTENCE_BOUNDARY.split(body):
            keys = attribute_sentence(sentence, index)
            mark = render(keys) if keys else ""
            sentences.append(_attach(sentence, mark) if mark else sentence)
        out_lines.append(prefix + " ".join(sentences))
    return "\n".join(out_lines)
