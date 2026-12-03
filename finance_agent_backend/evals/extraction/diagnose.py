"""Where a FAIL breaks: is the SEC value printed somewhere in the filing as we stored it, and how.

Each FAIL is searched in every stored chunk of the target filing (tables and note text), the whole answer first,
then each SEC fact it adds up. A value printed as a table row means the row reached the database and extraction
did not read it right; one printed only in a sentence means extraction would have to read note text; one found
nowhere was either dropped by ingestion or never printed (the SEC can tag a number the filing does not show).
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Optional, Tuple

from app.services.financial_tables import markdown_to_rows, parse_value_token
from evals.extraction.field import SecAnswer

# A stored figure matches when it rounds to the SEC value in millions; tables in thousands are tried too.
MATCH_TOLERANCE = 0.5 + 1e-6
THOUSANDS = 1_000

# "$ 455 million", "$2.748 billion": a figure in a sentence, in millions once its unit is applied.
_TEXT_FIGURE_RE = re.compile(r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(million|billion)\b", re.IGNORECASE)
_SNIPPET_CHARS = 90


class Where(Enum):
    IN_TABLE = "IN TABLE"  # a stored table row holds it: extraction misread or skipped the row
    IN_TEXT_ONLY = "IN TEXT ONLY"  # only a sentence holds it: extraction would have to read note text
    NOT_STORED = "NOT STORED"  # no stored chunk holds it: ingestion dropped it or the filing never prints it


@dataclass(frozen=True)
class StoredChunk:
    """One stored chunk of the target filing."""

    chunk_id: str
    chunk_index: int
    item: Optional[str]
    chunk_type: str  # "table" or "narrative"
    content: str


@dataclass(frozen=True)
class Hit:
    """Where a value was found: the table row label, or the sentence around the figure."""

    chunk: StoredChunk
    label: str
    in_table: bool


@dataclass(frozen=True)
class Location:
    """One searched value (the whole answer or one SEC fact), the best hit and how many others there were."""

    name: str
    value: float
    where: Where
    best: Optional[Hit] = None
    other_hits: int = 0


def _matches(printed: float, value: float) -> bool:
    printed, value = abs(printed), abs(value)  # "Less:" rows print a subtracted part in parentheses
    return abs(printed - value) <= MATCH_TOLERANCE or abs(printed / THOUSANDS - value) <= MATCH_TOLERANCE / THOUSANDS


def _table_hits(chunk: StoredChunk, value: float) -> List[Hit]:
    _, rows = markdown_to_rows(chunk.content)
    hits = []
    for row in rows:
        if any(isinstance(token, float) and _matches(token, value) for token in map(parse_value_token, row[1:])):
            hits.append(Hit(chunk, (row[0] or "").strip(), in_table=True))
    return hits


def _text_hits(chunk: StoredChunk, value: float) -> List[Hit]:
    hits = []
    for match in _TEXT_FIGURE_RE.finditer(chunk.content):
        number = float(match.group(1).replace(",", ""))
        in_millions = number * THOUSANDS if match.group(2).lower() == "billion" else number
        if abs(in_millions - abs(value)) <= MATCH_TOLERANCE:
            start = max(0, match.start() - _SNIPPET_CHARS)
            snippet = " ".join(chunk.content[start:match.end() + _SNIPPET_CHARS].split())
            hits.append(Hit(chunk, snippet, in_table=False))
    return hits


def _words(text: str) -> set:
    """Lowercase words of a label, a snake_case name or a CamelCase tag."""
    return {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", text)}


def locate(name: str, value: float, chunks: Iterable[StoredChunk]) -> Location:
    """Searches the stored chunks for `value`.

    The best hit shares a word with `name` (a bare number match is often a coincidence: another line with the same
    figure); among those a table row beats a sentence, then more shared words win.
    """
    hits = []
    for chunk in chunks:
        hits += _table_hits(chunk, value) if chunk.chunk_type == "table" else _text_hits(chunk, value)
    if not hits:
        return Location(name, value, Where.NOT_STORED)
    wanted = _words(name)

    def rank(hit: Hit) -> tuple:
        shared = len(wanted & _words(hit.label))
        return (shared == 0, not hit.in_table, -shared, hit.chunk.chunk_index)

    best = min(hits, key=rank)
    where = Where.IN_TABLE if best.in_table else Where.IN_TEXT_ONLY
    return Location(name, value, where, best, len(hits) - 1)


def diagnose(field_name: str, answer: SecAnswer, chunks: List[StoredChunk]) -> Tuple[Location, ...]:
    """The whole answer when one table row prints it, else each SEC fact it adds up (the whole for a single fact)."""
    whole = locate(field_name, answer.value, chunks)
    if whole.where is Where.IN_TABLE or len(answer.terms) <= 1:
        return (whole,)
    return tuple(locate(fact.tag, fact.value, chunks) for _, fact in answer.terms)


def summary(locations: Tuple[Location, ...]) -> str:
    """The labels found, in `Where` order: "IN TABLE", or "IN TABLE + IN TEXT ONLY" for a field split across both."""
    found = {location.where for location in locations}
    return " + ".join(where.value for where in Where if where in found)


def describe(heading: str, locations: Tuple[Location, ...]) -> str:
    """The heading with the labels found, then one line per searched value: its label and the row or sentence."""
    lines = [f"  {heading}: {summary(locations)}"]
    for location in locations:
        found = location.best
        if found is None:
            at = "no stored chunk prints it"
        else:
            kind = "row" if found.in_table else "text"
            at = f'{found.chunk.item or "no item"}, chunk {found.chunk.chunk_index} ({found.chunk.chunk_id[:8]}), {kind} "{found.label}"'
            if location.other_hits:
                at += f" (+{location.other_hits} other hit{'s' if location.other_hits > 1 else ''})"
        lines.append(f"    {location.name} {location.value:,.1f}: {location.where.value}  {at}")
    return "\n".join(lines)
