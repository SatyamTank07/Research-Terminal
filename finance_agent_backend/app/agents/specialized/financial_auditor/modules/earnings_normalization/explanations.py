"""What the filing says about one row: which brand was written down, which lawsuit was settled. A row names only a kind of
cost; the event behind it stands in the notes right under the table, or in a paragraph that gives the same amount.

A row points to its notes by a mark: "(3)" or "(a)" at the end of its label, or "2,3" in the cell after an amount. The
notes open the text after the table and may run over several chunks. A paragraph has no mark: a sentence counts only when
it prints the row's amount and names the same kind of event.

Some events stand in a paragraph only. Their sentence is also read for the year: a filing may tag the year before with the
newest period, and the sentence is what a reader sees.
"""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, FrozenSet, Iterable, List, Optional, Pattern, Sequence, Set, Tuple

from app.services.statement_tree import FilingTree

MAX_NOTE_CHARS = 700
MAX_SENTENCE_CHARS = 400
_CHUNKS_AFTER_TABLE = 6
_SENTENCE_END = re.compile(r"(?<=[.;])(?<!\bU\.S\.)\s+(?=[A-Z(])|\n\s*\n")
# A sum over several years, money not spent yet, a balance, an amount after tax or one booked straight into equity is no
# amount of one year's profit before tax.
_NOT_OF_THE_YEARS_PROFIT = re.compile(
    r"\bto date\b|\bcumulative|\bsince (?:the )?inception\b|\bexpects? to (?:incur|record|recognize)\b|\bthe balance of\b|"
    r"\bnet of (?:income )?tax(?:es)?\b|\bafter[- ]tax\b|\badditional paid-in capital\b", re.I)
# "the 2024 Restructuring Plan" and "the 2031 Notes" are names.
_YEAR_NAMED = re.compile(r"(\b[Ff]iscal (?:[Yy]ears? )?)?\b(20\d\d)\b(?! [A-Z])")
_BRACKETED = re.compile(r"^\(([a-z]|\d{1,2})\)\s+(\S.*)$")
_BARE = re.compile(r"^(\d{1,2})\s+([A-Z].*)$")
_LABEL_MARKS = re.compile(r"(?:\((?:[a-z]|\d{1,2})\)[\s,]*)+$")
_CELL_MARKS = re.compile(r"^\d{1,2}(?:\s*,\s*\d{1,2})*$")
_PAGE_FURNITURE = re.compile(r"^(?:\d{1,3}|table of contents|[^.$]{0,70})$", re.I)


@dataclass(frozen=True)
class Passage:
    """One sentence of the filing's text."""

    chunk_id: str
    text: str


def passages_of(tree: FilingTree) -> List[Passage]:
    """Every sentence with a dollar amount, in reading order."""
    prose = set(tree.prose)
    return [Passage(chunk_id, re.sub(r"\s+", " ", one).replace("$ ", "$").strip()) for chunk_id, text in tree.texts.items()
            if text in prose and "$" in text for one in _SENTENCE_END.split(text) if "$" in one]


def notes_of_row(tree: FilingTree, chunk_id: str, label: str) -> Tuple[str, ...]:
    """The notes of the row with this label, cut to the sentences that give an amount or a year."""
    marks: List[str] = []
    bare: List[str] = []
    for line in tree.texts.get(chunk_id, "").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.strip().startswith("|") and _plain(cells[0]) == _plain(label) and _plain(label):
            found = _LABEL_MARKS.search(cells[0])
            marks += re.findall(r"\(([a-z]|\d{1,2})\)", found.group(0)) if found else []
            bare += [mark.strip() for before, cell in zip(cells[1:], cells[2:])
                     if _CELL_MARKS.match(cell) and re.search(r"\d", before) for mark in cell.split(",")]
    if not (marks or bare):
        return ()
    notes, numbered_bare = _notes_under(tree, chunk_id)
    wanted = marks + (bare if numbered_bare and set(bare) <= notes.keys() else [])  # else the cell is an amount
    return tuple(text for mark in dict.fromkeys(wanted) if mark in notes and (text := _telling(notes[mark])))


def sentences_on(passages: Sequence[Passage], amounts: Iterable[float], kinds: Sequence[Pattern[str]]) -> Tuple[str, ...]:
    """Per amount ($ millions) the sentence that gives it and names one of `kinds`; the one with the most figures, which
    says most about what is inside."""
    found: List[str] = []
    for amount in amounts:
        telling = [one.text for one in _printing(passages, amount, kinds)]
        if telling:
            found.append(around(max(telling, key=lambda one: (one.count("$"), -len(one))), amount))
    return tuple(dict.fromkeys(found))


def sentence_of_event(passages: Sequence[Passage], amount: float, year: int, kinds: Sequence[Pattern[str]],
                      calendar: "FiscalCalendar") -> Optional[Tuple[int, Passage]]:
    """The sentence that tells of the event and the fiscal year it gives. `year` is the tagged one; it stands unless
    the sentences name another year, where one that names a single year says more than one that compares several.
    Several other years, or no sentence that prints the amount, give no answer."""
    telling = [one for one in _printing(passages, amount, kinds) if not _NOT_OF_THE_YEARS_PROFIT.search(one.text)]
    dated = {one: calendar.years_named(one.text) for one in telling}
    clear = [years for years in dated.values() if len(years) == 1]
    named = set().union(*(clear or dated.values()))
    if named and year not in named:
        if len(named) > 1:
            return None
        year = next(iter(named))
    best = min(telling, key=lambda one: (year not in dated[one], one.text.count("$"), len(one.text)), default=None)
    return (year, best) if best else None


class FiscalCalendar:
    """Turns the years a text names into the fiscal years they can mean, numbered as the filing is stored."""

    def __init__(self, tree: FilingTree, fiscal_year: int, years: Iterable[int]):
        newest_end = date.fromisoformat(tree.period_end)
        self._ends = {year: newest_end - timedelta(days=round(365.25 * (fiscal_year - year))) for year in years}
        # A year that ends early in the year is called after the year before by some companies: the newest is named most often.
        said = Counter(int(year) for text in tree.prose for fiscal, year in _YEAR_NAMED.findall(text) if fiscal)
        newest = said.most_common(1)[0][0] if said else fiscal_year
        behind = fiscal_year - newest if newest_end.month <= 6 else 0
        self._behind = behind if behind in (0, 1) else None

    def years_named(self, text: str) -> FrozenSet[int]:
        found: Set[int] = set()
        for fiscal, printed in _YEAR_NAMED.findall(text):
            if fiscal and self._behind is not None:
                found.add(int(printed) + self._behind)
            else:
                found |= {year for year, end in self._ends.items() if _days_in(int(printed), end) > 15} or {int(printed)}
        return frozenset(found)


def _days_in(calendar_year: int, fiscal_year_end: date) -> int:
    first = max(date(calendar_year, 1, 1), fiscal_year_end - timedelta(days=364))
    return (min(date(calendar_year, 12, 31), fiscal_year_end) - first).days + 1


def _printing(passages: Iterable[Passage], amount: float, kinds: Sequence[Pattern[str]]) -> List[Passage]:
    printed = printed_as(amount)
    return [one for one in passages if printed.search(one.text) and any(kind.search(one.text.lower()) for kind in kinds)]


def printed_as(amount: float) -> Pattern[str]:
    """The amount ($ millions) as prose prints it: whole millions, one decimal where the filing gives thousands, or
    billions when that loses nothing."""
    exact = f"{amount:,.1f}"
    millions = re.escape(exact[:-2]) + r"(?:\.0)?" if exact.endswith(".0") else re.escape(exact)
    forms = [millions + r"\s+million"]
    billions = f"{amount / 1000:.3f}"
    if abs(float(billions) * 1000 - amount) < 1e-6:
        whole, decimals = billions.split(".")
        decimals = decimals.rstrip("0")
        forms.append(whole + (rf"\.{decimals}0*" if decimals else r"(?:\.0+)?") + r"\s+billion")
    return re.compile(r"\$\s?(?:" + "|".join(forms) + ")")


def around(sentence: str, amount: float) -> str:
    """A long sentence cut to the part with the amount."""
    at = printed_as(amount).search(sentence)
    if len(sentence) <= MAX_SENTENCE_CHARS or at is None or at.end() <= MAX_SENTENCE_CHARS // 2:
        return _cut(sentence, MAX_SENTENCE_CHARS)
    start = sentence.index(" ", max(0, at.start() - MAX_SENTENCE_CHARS // 2)) + 1
    return "... " + _cut(sentence[start:], MAX_SENTENCE_CHARS)


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _plain(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _LABEL_MARKS.sub("", label.strip().lower())).strip()


def _notes_under(tree: FilingTree, chunk_id: str) -> Tuple[Dict[str, str], bool]:
    """Mark -> note, in the order 1, 2, 3 or a, b, c, and whether the marks are printed without brackets. Reading stops
    at the first line that belongs to no note."""
    order = list(tree.texts)
    at = order.index(chunk_id)
    notes: Dict[str, str] = {}
    pattern = None
    for following in order[at + 1:at + 1 + _CHUNKS_AFTER_TABLE]:
        for line in map(str.strip, tree.texts[following].splitlines()):
            if not line:
                continue
            pattern = pattern or next((one for one in (_BRACKETED, _BARE) if one.match(line)), None)
            match = pattern.match(line) if pattern else None
            if match and match.group(1) == _next_mark(notes, match.group(1)):
                notes[match.group(1)] = match.group(2)
            elif not (notes and _PAGE_FURNITURE.match(line)):
                return notes, pattern is _BARE
    return notes, pattern is _BARE


def _next_mark(notes: Dict[str, str], first: str) -> str:
    if not notes:
        return "a" if first.isalpha() else "1"
    last = list(notes)[-1]
    return chr(ord(last) + 1) if last.isalpha() else str(int(last) + 1)


def _telling(note: str) -> str:
    sentences: Sequence[str] = re.split(r"(?<=[.;])\s+(?=[A-Z(])", re.sub(r"\$\s+", "$", note))
    kept = " ".join(one for one in sentences if re.search(r"\$\d|\b20\d\d\b", one))
    return _cut(kept, MAX_NOTE_CHARS)
