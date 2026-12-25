"""Deterministic parsing and rendering of SEC financial statement tables.

Ingestion stores every table as a compact copy of its HTML grid (`ingestion/table_grid.py`): each printed cell in its
own column, blanks kept. This module reads each row's value for a year from that year's column. The year header row
names the years; a column headed by other text ("Note", "Change", "%") is never a year; the remaining columns that
carry numbers are paired with the years left to right, so a year row printed one column off its numbers, or a year
spread over two number columns, still lands on its own numbers; when they do not pair evenly, a column reads only under
a year printed over it or beside it between two years. An interim period ("Fourth Quarter 2031", "Three Months Ended")
is never a year. A blank cell is a missing value, never a neighbour's.

Shared by the ingestion parser (clean markdown for new filings) and the
Financial Auditor's statement extractor (re-parsing chunks already stored in
the database, no re-ingestion required).
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_YEAR_RE = re.compile(r"(?<![\d,.])((?:19|20)\d{2})(?![\d,.]\d)")
_DASH_TOKENS = {"—", "–", "-", "−", "— —"}
_SKIP_TOKENS = {"", "$", "%", ")", "(", "$)", "(%"}
_FOOTNOTE_RE = re.compile(r"\s*\((?:\d{1,2}|[a-z])\)\s*$")
# Annotations printed on a line item, not part of its name: a note reference and an allowance / reserve clause.
_NOTE_REFERENCE_RE = re.compile(r"\s*\((?:see\s+)?notes?\s+\d[\w\s,&-]*\)", re.IGNORECASE)
_ALLOWANCE_CLAUSE_RE = re.compile(r",?\s+(?:net of|less)\s+(?:the\s+)?(?:allowances?|reserves?)\b.*$", re.IGNORECASE)
_MD_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{3,}")
_PLACEHOLDER_HEADER_RE = re.compile(r"^Col_\d+$")

logger = logging.getLogger("finance_agent.financial_tables")


@dataclass
class StatementRow:
    """A single statement line: its label, values by fiscal year, and enclosing section header."""

    label: str
    norm_label: str
    values: Dict[int, float]
    tokens: List[float]
    index: int
    section: Optional[str] = None
    is_header: bool = False
    complete: bool = True
    cells: List[str] = field(default_factory=list)  # the row as printed, one entry per column


@dataclass
class StatementGrid:
    """A parsed financial statement table with detected fiscal periods."""

    periods: List[int]
    rows: List[StatementRow] = field(default_factory=list)
    title: Optional[str] = None
    scale_divisor: float = 1.0
    chunk_id: Optional[str] = None
    filing_year: Optional[int] = None
    intro: str = ""  # the sentence printed above the table ("Shares of common stock outstanding were as follows:")
    column_heads: List[str] = field(default_factory=list)  # each column's lowest header cell ("Shares", "Diluted")
    period_columns: Dict[int, List[int]] = field(default_factory=dict)  # each period's columns
    # The year row names a year in more than one column block (one per plan, segment or month): each period's columns
    # are its first block only, a part of the table rather than its total.
    repeated_years: bool = False

    @property
    def value_rows(self) -> List[StatementRow]:
        return [r for r in self.rows if not r.is_header]

    def index_of(self, pattern: str) -> Optional[int]:
        """Returns the row index of the first value row whose normalized label matches the regex."""
        rx = re.compile(pattern)
        for row in self.value_rows:
            if rx.search(row.norm_label):
                return row.index
        return None


def normalize_label(label: str) -> str:
    """Lowercases a line-item label, unifies quotes and whitespace, and strips footnote markers, note references
    ("(Notes 1 and 2)") and allowance clauses (", net of allowances of $16 and $23")."""
    s = (label or "").replace("’", "'").replace("‘", "'").replace("`", "'")
    s = " ".join(s.split()).strip().lower()
    s = _NOTE_REFERENCE_RE.sub("", s)
    s = _ALLOWANCE_CLAUSE_RE.sub("", s)
    s = _FOOTNOTE_RE.sub("", s)
    return s.rstrip(":,;").strip()


_NOT_NUMERIC = object()


def parse_value_token(cell: str):
    """
    Parses one table cell into a float.

    Returns None for structural filler (empty, lone ``$``/``%``/``)``), 0.0 for dashes,
    a negative float for parenthesized amounts, and ``_NOT_NUMERIC`` for text.
    """
    s = (cell or "").replace(" ", " ").replace(" ", " ").strip()
    if s in _SKIP_TOKENS:
        return None
    if s in _DASH_TOKENS or (s.startswith("$") and s[1:].strip() in _DASH_TOKENS):  # "$—": a "$" cell joined to its dash
        return 0.0
    if len(re.findall(r"\d[\d,]*(?:\.\d+)?", s)) > 1:
        return _NOT_NUMERIC  # a range ("0% - 14%", "2026 - 2062"): gluing its digits would invent a number
    negative = s.startswith("(") or s.endswith(")") or s.startswith("-") or s.startswith("−")
    core = re.sub(r"[\s$%,()−\-]", "", s)
    if not core:
        return None
    if not re.fullmatch(r"\d+(?:\.\d+)?", core):
        return _NOT_NUMERIC
    value = float(core)
    return -value if negative else value


def _find_scale_divisor(text: str) -> Optional[float]:
    """The divisor that turns the first unit `text` names into $ millions, or None when it names none."""
    # The first unit the caption names is the table's: "In millions, except number of shares, which are reflected
    # in thousands" states values in millions. "($000's omitted)" is the same as "in thousands".
    first = re.search(r"\bin (thousands|millions|billions)\b|(?<![\d,.])000['’‘]?s?\s+omitted\b", text.lower())
    if first is None:
        return None
    return {"thousands": 1000.0, "millions": 1.0, "billions": 0.001}[first.group(1) or "thousands"]


def _detect_scale_divisor(table_text: str, intro_text: str = "") -> float:
    """
    Converts '(in thousands)' / '(in billions)' captions into a divisor that yields $ millions.

    The table's own title and header rows decide; the sentence printed before the table ("... as follows
    (in millions):") is read only when the table names no unit, so a prose mention in it cannot override one.
    """
    for text in (table_text, intro_text):
        divisor = _find_scale_divisor(text)
        if divisor is not None:
            return divisor
    return 1.0


_MONTH_DAY_RE = re.compile(r"[A-Za-z]{3,}\.?\s+\d{1,2},?")
_CHANGE_HEAD_RE = re.compile(
    r"%|\bpercent|\bchange\b|\bincreases?\b|\bdecreases?\b|\bvariances?\b|\b(?:un)?favorable\b", re.IGNORECASE
)
# An interim period: a quarter, a half, a count of months under twelve or of weeks under 52. "Twelve months ended" and
# a 52- or 53-week year are the fiscal year.
_SUB_ANNUAL_RE = re.compile(
    r"\bquarters?\b|\bq[1-4]\b|\b[1-4]q\b|\b(?:first|second) half\b|\bh[12]\b"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|[1-9]|1[01])[- ]months?\b"
    r"|\b(?:[1-9]|[1-4]\d|twelve|thirteen|sixteen|twenty[- ]?\w*|thirty[- ]?\w*|forty)[- ]weeks?\b",
    re.IGNORECASE,
)


def _year_cell(cell: str) -> Optional[int]:
    """The year a header cell names as a fiscal-year period ("2031", "December 31, 2031", "Fiscal 2031"), else None."""
    years = _YEAR_RE.findall(cell or "")
    if len(years) != 1 or _SUB_ANNUAL_RE.search(cell):
        return None  # no year, a range / comparison ("2031 vs. 2030"), or an interim period ("Fourth Quarter 2031")
    rest = _MONTH_DAY_RE.sub("", _YEAR_RE.sub("", cell, count=1))
    return None if re.search(r"\d", rest) else int(years[0])


def _is_number(cell: str) -> bool:
    token = parse_value_token(cell)
    return token is not None and token is not _NOT_NUMERIC


def _year_columns(
    header: List[List[str]], column_heads: List[List[str]], body: List[List[str]], periods: List[int]
) -> Tuple[Dict[int, List[int]], bool]:
    """
    Each period's columns, and whether the year row names a year more than once (one block per plan or segment).

    The year row is the header row naming the most years. A column it heads with other text is never a year, nor is a
    column any header row above the numbers (`column_heads`) names as a percent or a change. When the number columns
    match the years one to one, or in equal groups (shares and dollars under each year), they pair by order; otherwise
    a number column takes the year printed over it, or the one at its left when it sits between two years. A year
    printed twice keeps the block of its first heading. An interim period named in another header row ("Three Months
    Ended" over the dates) leaves every column unread: its block cannot be told from the fiscal year's.
    """
    year_index = max(
        range(len(header)), key=lambda i: sum(_year_cell(c) is not None for c in header[i]), default=None
    )
    year_row = header[year_index] if year_index is not None else []
    width = max((len(row) for row in body), default=0)
    heads = [(j, _year_cell(c)) for j, c in enumerate(year_row) if c.strip()]
    # A year row printed without its label cell holds a year in the label column: each year sits one column left of
    # its numbers.
    if heads and heads[0][0] == 0 and all(year is not None for _, year in heads) and heads[-1][0] + 1 < width:
        heads = [(j + 1, year) for j, year in heads]
    text_columns = {j for j, year in heads if year is None and j > 0}
    text_columns |= {j for row in column_heads for j, c in enumerate(row) if j > 0 and _CHANGE_HEAD_RE.search(c)}
    number_columns = [
        j for j in range(1, width)
        if j not in text_columns and any(j < len(row) and _is_number(row[j]) for row in body)
    ]
    years = [year for _, year in heads if year is not None] or list(periods)  # years in one caption cell: order only
    repeated = len(set(years)) < len(years)
    if any(
        j > 0 and _SUB_ANNUAL_RE.search(c)
        for i, row in enumerate(column_heads) if i != year_index for j, c in enumerate(row)
    ):
        return {}, repeated

    heading_of: Dict[int, int] = {}  # number column -> index of its year heading in `years`
    if years and number_columns and len(number_columns) % len(years) == 0:
        size = len(number_columns) // len(years)
        heading_of = {j: i // size for i, j in enumerate(number_columns)}
    else:
        # A note, variance or stray column breaks the even pairing, so positions decide. A column between two years
        # is a split cell ("$" | "100") and reads under the year at its left; one left of the first year or right of
        # the last (a note, an unheaded variance) stays unread rather than take the year beside it.
        year_heads = [j for j, year in heads if year is not None]
        for j in number_columns:
            at_or_left = [hj for hj, _ in heads if hj <= j]
            if at_or_left and at_or_left[-1] in year_heads and j <= year_heads[-1]:
                heading_of[j] = year_heads.index(at_or_left[-1])

    first_heading = {}
    for i, year in enumerate(years):
        first_heading.setdefault(year, i)
    columns: Dict[int, List[int]] = {}
    for j in sorted(heading_of):
        year = years[heading_of[j]]
        if heading_of[j] == first_heading[year]:
            columns.setdefault(year, []).append(j)
    return columns, repeated


def parse_statement_rows(
    rows: List[List[str]],
    title: Optional[str] = None,
    context_text: str = "",
) -> StatementGrid:
    """
    Parses raw cell rows (first cell = label) into a StatementGrid.

    Periods are the distinct years found in the leading rows before the first row that carries numeric values. Each
    row's value for a period is the one number in that period's columns (`_year_columns`); an empty column is a missing
    value, two numbers under one period are no value (never a guess). `tokens` holds the row's numbers in the period
    columns, or every number when the table has no periods (a note with "Current / Long-Term" columns).
    """
    periods: List[int] = []
    body_start = 0
    for i, row in enumerate(rows):
        cells = [c for c in row if c is not None]
        numeric = [
            t for t in (parse_value_token(c) for c in cells[1:])
            if t is not None and t is not _NOT_NUMERIC
        ]
        row_years = [int(y) for c in cells for y in _YEAR_RE.findall(c)]
        bare_year_cells = all(
            _YEAR_RE.fullmatch(c.strip()) for c in cells[1:] if parse_value_token(c) not in (None, _NOT_NUMERIC)
        )
        if numeric and not (row_years and bare_year_cells):
            body_start = i
            break
        if periods and not row_years:
            # First label-only row after the period header (e.g. "Revenues") starts the body.
            body_start = i
            break
        for y in row_years:
            if y not in periods:
                periods.append(y)
        body_start = i + 1

    # The unit sits in the title or the header rows: the rows up to the first one carrying values.
    header_end = next(
        (i for i in range(body_start, len(rows)) if any(
            t is not None and t is not _NOT_NUMERIC for t in (parse_value_token(c) for c in rows[i][1:])
        )),
        len(rows),
    )
    header_text = " ".join(" ".join(c for c in row if c) for row in rows[:header_end])

    grid = StatementGrid(
        periods=periods,
        title=title,
        scale_divisor=_detect_scale_divisor(f"{title or ''} {header_text}", context_text),
    )
    header = [[c or "" for c in row] for row in rows[:body_start]]
    body = [[c or "" for c in row] for row in rows[body_start:]]
    column_heads = [[c or "" for c in row] for row in rows[:header_end]]
    columns, grid.repeated_years = _year_columns(header, column_heads, body, periods) if periods else ({}, False)
    period_columns = sorted(j for cols in columns.values() for j in cols)
    grid.period_columns = columns
    width = max((len(row) for row in rows), default=0)
    grid.column_heads = [
        next((row[j].strip() for row in reversed(column_heads) if j < len(row) and row[j].strip()), "")
        for j in range(width)
    ]

    section: Optional[str] = None
    for i, row in enumerate(body, start=body_start):
        if not row:
            continue
        label = row[0].strip().strip("*").strip()
        if periods:
            tokens = [parse_value_token(row[j]) for j in period_columns if j < len(row) and _is_number(row[j])]
        else:
            tokens = [parse_value_token(c) for c in row[1:] if _is_number(c)]

        if not label and not tokens:
            continue
        if not tokens:
            section = label
            grid.rows.append(
                StatementRow(label=label, norm_label=normalize_label(label), values={},
                             tokens=[], index=i, section=None, is_header=True, cells=row)
            )
            continue

        values: Dict[int, float] = {}
        for period, cols in columns.items():
            numbers = [parse_value_token(row[j]) for j in cols if j < len(row) and _is_number(row[j])]
            if len(numbers) == 1:
                values[period] = numbers[0]
        grid.rows.append(
            StatementRow(
                label=label,
                norm_label=normalize_label(label),
                values=values,
                tokens=tokens,
                index=i,
                section=normalize_label(section) if section else None,
                complete=bool(periods) and all(p in values for p in periods),
                cells=row,
            )
        )
    return grid


def markdown_to_rows(markdown: str):
    """Splits a stored markdown table chunk into (title, cell rows), dropping placeholder headers."""
    title = None
    rows: List[List[str]] = []
    for line in (markdown or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip() or title
            continue
        if stripped.startswith("**") and stripped.endswith("**") and not rows:
            title = stripped.strip("*").strip() or title
            continue
        if not stripped.startswith("|"):
            continue
        if _MD_SEPARATOR_RE.match(stripped):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        cells = ["" if _PLACEHOLDER_HEADER_RE.match(c) else c for c in cells]
        rows.append(cells)
    return title, rows


def _table_intro(markdown: str) -> str:
    """The text the chunker printed before the table (title, grid): the sentence that introduces it."""
    intro: List[str] = []
    for line in (markdown or "").splitlines():
        stripped = line.strip()
        if stripped.startswith(("#", "|", "**")):
            break
        intro.append(stripped)
    return " ".join(intro)


def _table_blocks(markdown: str) -> List[str]:
    """The chunk's tables, each with the text printed above it: a statement split by a page break holds two."""
    blocks: List[List[str]] = [[]]
    has_rows = ended = False  # a table ends at the first line that is not a row (markdown tables hold no blank line)
    for line in (markdown or "").splitlines():
        stripped = line.strip()
        is_row = stripped.startswith("|")
        if has_rows and ended and stripped:
            blocks.append([])
            has_rows = ended = False
        if is_row:
            has_rows = True
        elif has_rows:
            ended = True
        blocks[-1].append(line)
    return ["\n".join(block) for block in blocks]


def _is_title_table(rows: List[List[str]]) -> bool:
    """A one- or two-cell table printing only words (a statement's name set as a table), no year or number."""
    cells = [c for row in rows for c in row if c.strip()]
    return (
        any(c.isalpha() for cell in cells for c in cell)  # a lone "$" is no name
        and all(sum(1 for c in row if c.strip()) <= 2 for row in rows)
        and not any(_is_number(c) or _YEAR_RE.search(c) for c in cells)
    )


def parse_statement_table(
    markdown: str,
    chunk_id: Optional[str] = None,
    filing_year: Optional[int] = None,
) -> StatementGrid:
    """
    Parses a stored markdown statement chunk into one StatementGrid.

    A chunk can hold several tables (a statement split by a page break, joined at ingestion). Each is read with its own
    year header; one printed without a header is read with the previous table's header when it has as many columns,
    else skipped with a warning; a title-only table or a caption without numbers names the statement, and a page number
    or lone "$" is skipped. A table without years that comes first gives way to the first one with years. Row indexes run on across the tables, so
    statement order (sections, subtotals) holds.
    """
    grid: Optional[StatementGrid] = None
    title_table: Optional[str] = None
    previous_header: List[List[str]] = []
    offset = 0
    for block in _table_blocks(markdown):
        block_title, rows = markdown_to_rows(block)
        if not rows:
            continue
        if _is_title_table(rows):
            title_table = title_table or " ".join(c for row in rows for c in row if c.strip())
            continue
        part = parse_statement_rows(rows, title=block_title, context_text=_table_intro(block))
        if not part.periods and not part.rows and not (grid is not None and grid.periods):
            # Header cells only, no years: a caption of three or more words names the statement; a page number, a
            # lone "$" or any table with a number is noise.
            cells = [c for row in rows for c in row if c.strip()]
            if not any(_is_number(c) for c in cells) and any(c.isalpha() for cell in cells for c in cell):
                title_table = title_table or " ".join(cells)
            continue
        if not part.periods and grid is not None and grid.periods:
            if not previous_header or len(previous_header[0]) != max(len(r) for r in rows):
                logger.warning(f"parse_statement_table: chunk {chunk_id}: a table without a year header and with "
                               f"another width than the one before it is skipped")
                continue
            rows = previous_header + rows
            part = parse_statement_rows(rows, title=block_title)
        body_start = min((r.index for r in part.rows), default=len(rows))
        if part.periods:
            previous_header = rows[:body_start]
        for row in part.rows:
            row.index += offset
        offset += len(rows)
        if grid is None:
            grid = part
        elif part.periods and not grid.periods:
            part.title = part.title or grid.title  # a table without years before the statement is no part of it
            grid = part
        elif part.periods and not set(part.periods) & set(grid.periods):
            logger.warning(f"parse_statement_table: chunk {chunk_id}: a table with other years is skipped")
        else:
            grid.rows.extend(part.rows)
            grid.repeated_years = grid.repeated_years or part.repeated_years
    grid = grid or StatementGrid(periods=[])
    grid.title = grid.title or title_table
    grid.intro = _table_intro(markdown)
    grid.chunk_id = chunk_id
    grid.filing_year = filing_year
    return grid


def _format_number(value: float) -> str:
    if value == 0:
        return "—"
    magnitude = abs(value)
    body = f"{magnitude:,.2f}" if magnitude != int(magnitude) else f"{magnitude:,.0f}"
    return f"({body})" if value < 0 else body


def is_well_formed(grid: StatementGrid, min_ratio: float = 0.8) -> bool:
    """True when periods were detected and most value rows map cleanly onto them."""
    value_rows = grid.value_rows
    if not grid.periods or not value_rows:
        return False
    complete = sum(1 for r in value_rows if r.complete and len(r.tokens) == len(grid.periods))
    return complete / len(value_rows) >= min_ratio


def render_clean_statement(grid: StatementGrid, period_label: str = "FY") -> str:
    """Renders a StatementGrid as a compact `| Line item | FY2025 | FY2024 |` markdown table."""
    if not grid.periods:
        return ""
    lines = []
    if grid.title:
        lines.append(f"**{grid.title}**\n")
    header = ["Line item"] + [f"{period_label}{p}" for p in grid.periods]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| :--- | " + " | ".join(["---:"] * len(grid.periods)) + " |")
    for row in grid.rows:
        if row.is_header:
            lines.append(f"| **{row.label}** | " + " | ".join([""] * len(grid.periods)) + " |")
            continue
        cells = [_format_number(row.values[p]) if p in row.values else "" for p in grid.periods]
        lines.append(f"| {row.label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
