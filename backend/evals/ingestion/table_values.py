"""Step 18: are the stored tables' numbers the ones the filing prints, in the right row and column?

Ingestion stores each HTML table as one chunk: a compact grid (every cell's printed text in its own column, empty
columns and lone "$" / ")" cells merged away; chunk metadata table_format "grid") or, in filings ingested before it,
a clean statement table (`| Line item | 2025 | 2024 |`, rebuilt from the row's numbers) or a raw grid (`Col_N`
headers, one stored cell per HTML cell). Each tagged HTML table
(`html_tables`) is matched to the chunk sharing the most of its numbers and row labels (a table printed twice, as in
Item 7 and Item 8, is graded against each copy and the better one kept). Stored cells are read as the Auditor reads
them (`parse_value_token`: parentheses = negative, a dash = 0); a cell holding a range or text gives its numbers.
A row is found by its first label: its first cell with a letter, else its first cell's digits (a year).

Three checks per filing, each PASS at MIN_SHARE or more:
  table_values  every tagged number is stored with its printed sign (a caption number: in the row's stored text);
  table_cells   every tagged number sits in its row and column: in a compact grid, the stored column most numbers of
                its HTML column sit in (a row shifted away from its column's majority is caught), and the column of the
                period header the HTML prints above it (a whole column shifted against its header is caught); in a
                clean table,
                the column at its HTML column's
                position (the HTML value columns are those of the most common row layout with as many columns as the
                stored table; each number snaps to the nearest, so a "$" cell or colspan shifting a row does not move
                it); in a raw grid, the cell at the same position as its HTML cell;
  table_labels  every row keeps all its text cells (a second column such as the balance-sheet line a lease sits on,
                "13 years"); step 16 counts an item's words, so it cannot see a few words dropped from a row.
Every wrong number is listed with its reason:
  NOT STORED   no table chunk holds any of the table's numbers;
  VALUE        the number is not in the chunk;    ROUNDED  only its 2-decimal rounding is (0.7467 stored as 0.75);
  SIGN         only its opposite is;              CAPTION  a caption number missing from the row's stored text;
  ROW LOST     no stored row has its first label;
  WRONG CELL   the row is found, the number is not in its column / cell;
  TEXT LOST    the row is found, a text cell is not (graded per row, by table_labels).
No tagged table in the HTML: all three UNVERIFIED (neither pass nor fail).
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from app.services.financial_tables import markdown_to_rows, parse_value_token
from evals.ingestion.check import CheckResult
from evals.ingestion.html_statements import numbers_in
from evals.ingestion.html_tables import _PERIOD, LETTER, HtmlFact, HtmlRow, HtmlTable
from evals.ingestion.stored import StoredTable

MIN_SHARE = 0.99
CHECKS = ("table_values", "table_cells", "table_labels")
CLEAN_HEADER = "Line item"  # first header cell of a clean statement table (render_clean_statement)


def _pct(share: float) -> str:
    # One decimal, rounded down, so 98.96% never reads as the 99% bar.
    return f"{math.floor(share * 1000) / 10:.1f}%"


def cell_values(cell: str) -> List[float]:
    """A stored cell's numbers as the Auditor reads them; a range or a text cell gives its numbers, unsigned."""
    token = parse_value_token(cell)
    if token is None:
        return []
    if isinstance(token, float):
        return [token]
    return [float(n) for n in numbers_in(cell)]


def _close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-6


def _letters(text: str) -> str:
    return re.sub(r"[^a-z]+", " ", text.lower()).strip()


def first_label(cells: Sequence[str]) -> str:
    """The row's first cell with a letter (letters only, so "(1)" footnotes and "$" do not count), else the digits of
    its first cell with a digit ("2026" in a maturity table, a total row's first amount; a lone "$" cell is layout)."""
    for cell in cells:
        if LETTER.search(cell):
            return _letters(cell)
    first = next((cell for cell in cells if re.search(r"\d", cell)), "")
    return "#" + re.sub(r"\D", "", first)


def all_labels(cells: Sequence[str]) -> str:
    """Every text cell of the row, letters only."""
    return _letters(" ".join(cell for cell in cells if LETTER.search(cell)))


def _key(value: float) -> float:
    return round(abs(value), 6)


@dataclass(frozen=True)
class Chunk:
    table: StoredTable
    rows: Tuple[Tuple[str, ...], ...]  # the stored rows' cells; for a clean table, the header row first
    clean: bool
    title: str
    grid: bool = False  # ingestion's compact HTML grid

    @property
    def where(self) -> str:
        return f"{self.table.item or 'no label'} '{self.title[:60]}'"


def read_chunk(table: StoredTable) -> Chunk:
    title, rows = markdown_to_rows(table.content)
    rows = [tuple(row) for row in rows if row]
    clean = bool(rows) and rows[0][0] == CLEAN_HEADER
    shown = title or next((" ".join(c for c in row if c) for row in rows if any(c for c in row) and not clean), "")
    return Chunk(table, tuple(rows), clean, shown, table.grid)


@dataclass(frozen=True)
class WrongNumber:
    html_table: int  # position of the HTML table (stable across re-ingestion, unlike the stored chunk)
    table: str  # where it is stored ("Item 8 'title'"), or the HTML table's first row when it is not
    row: str  # the HTML row's labels
    reason: str
    values: Tuple[float, ...]


@dataclass
class Grade:
    numbers: int = 0  # tagged numbers (table_values)
    stored: int = 0
    placed_of: int = 0  # column numbers (table_cells; caption numbers have no column)
    placed: int = 0
    rows: int = 0  # rows (table_labels)
    labelled: int = 0
    wrong: List[WrongNumber] = field(default_factory=list)

    def add(self, other: "Grade") -> None:
        for name in ("numbers", "stored", "placed_of", "placed", "rows", "labelled"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.wrong += other.wrong


def _row_name(row: HtmlRow) -> str:
    return " | ".join(cell for cell in row.cells if LETTER.search(cell))[:80] or "(no label)"


def _layout(table: HtmlTable, columns: int) -> Optional[Tuple[int, ...]]:
    """The most common HTML row layout (value columns) with `columns` columns, the wider-spaced on a tie."""
    layouts = Counter(tuple(sorted({f.column for f in row.facts if not f.caption})) for row in table.rows)
    fits = [(count, layout) for layout, count in layouts.items() if len(layout) == columns]
    return max(fits)[1] if fits else None


def _match_row(row: HtmlRow, chunk: Chunk, used: set) -> Optional[int]:
    """The unused stored row with the same first label holding the most of the row's numbers (the earlier on a tie)."""
    label = first_label(row.cells)
    want = Counter(_key(f.value) for f in row.facts)
    found = [i for i, cells in enumerate(chunk.rows) if i not in used and first_label(cells) == label]
    if not found:
        return None

    def overlap(i: int) -> int:
        return sum((want & Counter(_key(v) for cell in chunk.rows[i] for v in cell_values(cell))).values())

    return max(found, key=lambda i: (overlap(i), -i))


def _cells_holding(stored_row: Sequence[str], value: float) -> List[int]:
    return [i for i, cell in enumerate(stored_row) if not LETTER.search(cell) and any(_close(v, value) for v in cell_values(cell))]


def _period_column(chunk: Chunk, j: int, period: Tuple[str, int]) -> Optional[int]:
    """The stored column of a period header above stored row j: the nearest row above it holding the header's text
    (its nth copy, for a row printing the same text twice); None when no stored row above holds it. A period header
    never sits in the label column: a year there is a row label ("2026  2,189") or a header row the filer printed
    without its label cell (its years one column left of their values), so that row gives no column."""
    text, nth = period
    for stored in reversed(chunk.rows[:j]):
        columns = [i for i, cell in enumerate(stored) if cell == text]
        if not columns:
            continue
        return columns[nth] if not _PERIOD.match(stored[0]) and len(columns) > nth else None
    return None


def _grid_columns(table: HtmlTable, chunk: Chunk, matches: Sequence[Optional[int]]) -> Dict[int, int]:
    """HTML column -> the stored column most of its numbers sit in (the leftmost on a tie)."""
    votes: Dict[int, Counter] = defaultdict(Counter)
    for row, j in zip(table.rows, matches):
        if j is None:
            continue
        for fact in row.facts:
            if not fact.caption:
                votes[fact.column].update(_cells_holding(chunk.rows[j], fact.value))
    return {column: max(counts, key=lambda c: (counts[c], -c)) for column, counts in votes.items() if counts}


def grade_table(table: HtmlTable, chunk: Chunk) -> Grade:
    """The table's numbers, cells and labels checked against one stored chunk."""
    grade = Grade()
    # value cells only: a number in a text cell ("Note 1", a caption) is checked as a caption, never as a value
    signed = Counter(round(v, 6) for cells in chunk.rows for cell in cells if not LETTER.search(cell) for v in cell_values(cell))
    layout = _layout(table, len(chunk.rows[0]) - 1) if chunk.clean and chunk.rows else None
    used: set = set()
    matches: List[Optional[int]] = []
    for row in table.rows:
        j = _match_row(row, chunk, used)
        if j is not None:
            used.add(j)
        matches.append(j)
    grid_columns = _grid_columns(table, chunk, matches) if chunk.grid else {}
    for row, j in zip(table.rows, matches):
        wrong: Dict[str, List[float]] = defaultdict(list)
        stored_row = chunk.rows[j] if j is not None else ()
        stored_text = " ".join(cell for cell in stored_row if LETTER.search(cell))
        for fact in row.facts:
            grade.numbers += 1
            if fact.caption:
                if any(_close(float(n), abs(fact.value)) for n in numbers_in(stored_text)):
                    grade.stored += 1
                else:
                    wrong["CAPTION"].append(fact.value)
                continue
            if signed[round(fact.value, 6)]:
                grade.stored += 1
            elif signed[round(-fact.value, 6)]:
                wrong["SIGN"].append(fact.value)
            elif signed[round(round(fact.value, 2), 6)] or signed[round(-round(fact.value, 2), 6)]:
                wrong["ROUNDED"].append(fact.value)
            else:
                wrong["VALUE"].append(fact.value)
            grade.placed_of += 1
            if j is None:
                wrong["ROW LOST"].append(fact.value)
                continue
            if chunk.grid:
                at = grid_columns.get(fact.column)
            elif chunk.clean:
                at = None if layout is None else 1 + min(range(len(layout)), key=lambda a: abs(layout[a] - fact.column))
            else:
                at = fact.cell
            got = cell_values(stored_row[at]) if at is not None and at < len(stored_row) else []
            under_header = True
            if chunk.grid and fact.period is not None:
                header_at = _period_column(chunk, j, fact.period)
                under_header = header_at is None or header_at in _cells_holding(stored_row, fact.value)
            if under_header and any(_close(v, fact.value) for v in got):
                grade.placed += 1
            else:
                wrong["WRONG CELL"].append(fact.value)
        grade.rows += 1
        if j is not None and all_labels(stored_row) == all_labels(row.cells):
            grade.labelled += 1
        elif j is not None:
            wrong["TEXT LOST"] = []
        grade.wrong += [WrongNumber(table.position, chunk.where, _row_name(row), reason, tuple(values)) for reason, values in wrong.items()]
    return grade


def _score(table: HtmlTable, chunk_numbers: Counter, chunk_labels: set) -> int:
    numbers = Counter(_key(f.value) for f in table.facts)
    labels = {first_label(row.cells) for row in table.rows}
    return sum((numbers & chunk_numbers).values()) + len(labels & chunk_labels)


def _not_stored(table: HtmlTable) -> Grade:
    facts = table.facts
    grade = Grade(numbers=len(facts), placed_of=sum(not f.caption for f in facts), rows=len(table.rows))
    where = f"HTML table {table.position} '{_row_name(table.rows[0])[:60]}'"
    grade.wrong = [WrongNumber(table.position, where, _row_name(row), "NOT STORED", tuple(f.value for f in row.facts)) for row in table.rows]
    return grade


def grade_filing(tables: Sequence[HtmlTable], stored: Sequence[StoredTable]) -> Grade:
    chunks = [read_chunk(table) for table in stored]
    chunk_numbers = [Counter(_key(v) for cells in c.rows for cell in cells for v in cell_values(cell)) for c in chunks]
    chunk_labels = [{first_label(cells) for cells in c.rows} for c in chunks]
    total = Grade()
    for table in tables:
        numbers = Counter(_key(f.value) for f in table.facts)
        scores = [_score(table, n, l) for n, l in zip(chunk_numbers, chunk_labels)]
        top = max(scores, default=0)
        if not chunks or not any((numbers & chunk_numbers[i]).values() for i, s in enumerate(scores) if s == top):
            total.add(_not_stored(table))
            continue
        graded = [grade_table(table, chunks[i]) for i, s in enumerate(scores) if s == top]
        total.add(max(graded, key=lambda g: (g.placed, g.labelled, g.stored)))
    return total


def _result(check: str, passed: int, of: int, what: str, wrong: Counter) -> CheckResult:
    share = passed / of if of else 1.0
    reasons = ", ".join(f"{reason} {count}" for reason, count in wrong.most_common())
    detail = f"{passed:,} of {of:,} {what} ({_pct(share)})" + (f"; {reasons}" if reasons else "")
    return CheckResult(check, share >= MIN_SHARE, detail, _pct(share))


VALUE_REASONS = ("NOT STORED", "VALUE", "ROUNDED", "SIGN", "CAPTION")
CELL_REASONS = ("NOT STORED", "ROW LOST", "WRONG CELL")


def check_table_values(tables: Sequence[HtmlTable], stored: Sequence[StoredTable]) -> Tuple[List[CheckResult], List[WrongNumber]]:
    """The three checks (CHECKS order) and every wrong number, one entry per HTML row and reason."""
    if not tables:
        detail = "UNVERIFIED: no XBRL-tagged table in the HTML"
        return [CheckResult(check, None, detail, "UNVERIFIED") for check in CHECKS], []
    grade = grade_filing(tables, stored)

    def count(reasons: Sequence[str], rows: bool = False) -> Counter:
        return Counter({r: n for r, n in Counter(
            w.reason for w in grade.wrong for _ in ([None] if rows else w.values)
        ).items() if r in reasons})

    results = [
        _result("table_values", grade.stored, grade.numbers, "tagged numbers stored with their sign", count(VALUE_REASONS)),
        _result("table_cells", grade.placed, grade.placed_of, "numbers in their row and column", count(CELL_REASONS)),
        _result("table_labels", grade.labelled, grade.rows, "rows with all their text cells",
                count(("NOT STORED", "ROW LOST", "TEXT LOST"), rows=True)),
    ]
    return results, grade.wrong
