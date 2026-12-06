"""Every inline-XBRL tagged table of the original HTML, row by row: the answer key for step 18.

Each tagged number (`ix:nonFraction`, the innermost tag when two are nested) is kept with where it is printed:
  the row's cell texts, so the row can be found again in the stored chunk by its labels;
  the cell it sits in (its position in the row) and the column it starts at (colspans added up), so its place in the
  stored table can be checked;
  its printed sign: parentheses in its own cell, or "(" ending the cell before / ")" starting the cell after (filers
  split "$ (", the number and ")" over separate cells), or a leading minus. The XBRL `sign` attribute is not used: it
  is the concept's sign, not what the page prints ("Purchases of property" shows "(1,234)" for a positive value).
The period header above it is kept too: the nearest row above it made only of period cells ("2025", "Dec. 31,
2025", behind at most a first label cell), and its cell covering the number's column, as its text and which of the
row's equal texts it is. A number no period cell covers has none, and neither does one whose period cell sits over several number
columns of the table.
A number printed inside a text cell ("Common stock, $0.00001 par value", "13 years") is a caption number: it has no
column. A number printed as a dash or a word (a nil fact) is no number and is left out. Untagged tables (most of
Item 7) have no answer key and are left out.
"""

import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from evals.ingestion.html_statements import number_value

LETTER = re.compile(r"[A-Za-z]")
_MINUS = re.compile(r"^\$?\s*[-−]\s*\d")
_PERIOD = re.compile(r"^(?:[A-Za-z]{3,9}\.? \d{1,2}, )?(?:19|20)\d{2}$")


@dataclass(frozen=True)
class HtmlFact:
    value: float  # signed as printed
    caption: bool  # printed inside a text cell: no column
    cell: Optional[int]  # position of its cell in the row (None for a caption number)
    column: Optional[int]  # first column of its cell, colspans added up (None for a caption number)
    period: Optional[Tuple[str, int]] = None  # the period header above it: its text, and which of the row's equal texts


@dataclass(frozen=True)
class HtmlRow:
    cells: Tuple[str, ...]  # every cell's text, whitespace collapsed
    facts: Tuple[HtmlFact, ...]


@dataclass(frozen=True)
class HtmlTable:
    position: int  # among the HTML's tables, in document order
    rows: Tuple[HtmlRow, ...]  # the rows holding at least one tagged number

    @property
    def facts(self) -> List[HtmlFact]:
        return [fact for row in self.rows for fact in row.facts]


def cell_text(cell: Tag) -> str:
    return " ".join(cell.get_text(" ", strip=True).split())


def _negative(texts: List[str], i: int) -> bool:
    own = texts[i]
    before = texts[i - 1] if i > 0 else ""
    after = texts[i + 1] if i + 1 < len(texts) else ""
    return "(" in own or ")" in own or before.endswith("(") or after.startswith(")") or _MINUS.match(own) is not None


def _colspan(cell: Tag) -> int:
    try:
        return max(1, int(cell.get("colspan", 1) or 1))
    except ValueError:
        return 1


def _period_header(texts: List[str], columns: List[int], spans: List[int]) -> List[Tuple[int, int, str, int]]:
    """A row made only of period cells (behind at most a first label cell) as (first column, end, text, nth equal text)."""
    shown = [i for i, text in enumerate(texts) if text]
    periods = [i for i in shown if _PERIOD.match(texts[i])]
    if not periods or any(i not in periods and i != shown[0] for i in shown):
        return []
    seen: Counter = Counter()
    header = []
    for i in periods:
        header.append((columns[i], columns[i] + spans[i], texts[i], seen[texts[i]]))
        seen[texts[i]] += 1
    return header


def table_rows(table: Tag) -> List[HtmlRow]:
    pending: List[Tuple[Tuple[str, ...], List[HtmlFact], List[Optional[Tuple[int, int]]]]] = []
    header: List[Tuple[int, int, str, int]] = []
    header_no = 0  # which header row is in force, so equal cells of two header rows are told apart
    columns_under: Dict[Tuple[int, int], set] = defaultdict(set)  # header cell -> the number columns it sits over
    for tr in table.find_all("tr"):
        tags = [f for f in tr.find_all("ix:nonfraction") if f.find("ix:nonfraction") is None]
        cells = tr.find_all(["td", "th"])
        texts = [cell_text(cell) for cell in cells]
        spans = [_colspan(cell) for cell in cells]
        columns, column = [], 0
        for span in spans:
            columns.append(column)
            column += span
        if not tags:
            found = _period_header(texts, columns, spans)
            if found:
                header, header_no = found, header_no + 1
            continue
        position = {id(cell): i for i, cell in enumerate(cells)}
        facts: List[HtmlFact] = []
        keys: List[Optional[Tuple[int, int]]] = []
        for tag in tags:
            value = number_value(tag.get_text(""))
            cell = tag.find_parent(["td", "th"])
            if value is None or cell is None or id(cell) not in position:
                continue
            i = position[id(cell)]
            if LETTER.search(texts[i]):
                facts.append(HtmlFact(float(value), True, None, None))
                keys.append(None)
                continue
            signed = -float(value) if _negative(texts, i) else float(value)
            over = next(((start, text, nth) for start, end, text, nth in header if start <= columns[i] < end), None)
            facts.append(HtmlFact(signed, False, i, columns[i], (over[1], over[2]) if over else None))
            keys.append((header_no, over[0]) if over else None)
            if over:
                columns_under[(header_no, over[0])].add(columns[i])
        if facts:
            pending.append((tuple(texts), facts, keys))
    # A period cell over several number columns of the table (a year over "Gross", "Accumulated amortization", "Net",
    # or over "Shares" and "Amount") sits over none of them in particular: their numbers keep no period.
    rows: List[HtmlRow] = []
    for texts, facts, keys in pending:
        kept = [replace(f, period=None) if key is not None and len(columns_under[key]) > 1 else f for f, key in zip(facts, keys)]
        rows.append(HtmlRow(texts, tuple(kept)))
    return rows


def find_tables(html: str) -> List[HtmlTable]:
    """Every HTML table holding at least one tagged number, in document order."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    tables = []
    for position, table in enumerate(soup.find_all("table")):
        rows = table_rows(table)
        if rows:
            tables.append(HtmlTable(position, tuple(rows)))
    return tables


def read_tables(path: Path) -> List[HtmlTable]:
    return find_tables(path.read_text(encoding="utf-8", errors="ignore"))
