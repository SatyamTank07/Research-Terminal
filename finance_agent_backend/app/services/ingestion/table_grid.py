"""An HTML table as a compact copy of its grid: every cell's printed text, each in its own column.

Nothing is reinterpreted: numbers keep their printed digits and sign, labels and every other text cell stay where the
filing puts them, a blank stays blank under its own year. Only the HTML's layout noise goes:
  - a lone "$" or "(" cell joins the number after it, a lone ")" or "%" cell the number before it;
  - a number joined with the closing cell after it ("(338" + ")") sits in whichever of the two columns more of the
    table's other values use, so a negative printed one column early (its "(" in the "$" column) lines up with them;
  - a cell spanning several columns (a year over its "$" / number / ")" cells) sits in the spanned column most other
    cells use, so it lands over its values; where no cell of width one is there to vote (every number spans two
    columns), the spanned column most other spanning cells cover decides, so a year and its values agree;
  - columns and rows left empty everywhere are dropped.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from bs4 import Tag

_JOIN_NEXT = {"$", "(", "$("}
_JOIN_PREVIOUS = {")", "%", ")%", "%)"}


@dataclass
class _Cell:
    text: str
    start: int  # first HTML column it covers (colspans added up)
    span: int
    closed_at: Optional[int] = None  # the column of a ")" / "%" cell joined to this number, when one column wide


def _text(cell: Tag) -> str:
    return " ".join(cell.get_text(" ", strip=True).split()).replace("$ ", "$").replace(" %", "%")


def _colspan(cell: Tag) -> int:
    try:
        return max(1, int(cell.get("colspan", 1) or 1))
    except (TypeError, ValueError):
        return 1


def _read_row(tr: Tag) -> List[_Cell]:
    cells, column = [], 0
    for td in tr.find_all(["td", "th"]):
        span = _colspan(td)
        cells.append(_Cell(_text(td), column, span))
        column += span
    return cells


def _join_fillers(cells: List[_Cell]) -> List[_Cell]:
    """The row's non-empty cells, with lone "$" / "(" / ")" / "%" cells joined to their number."""
    kept: List[_Cell] = []
    pending = ""
    for cell in cells:
        if not cell.text:
            continue
        if cell.text in _JOIN_NEXT:
            pending += cell.text
            continue
        if cell.text in _JOIN_PREVIOUS and kept:
            kept[-1].text += cell.text
            if cell.span == 1 and kept[-1].span == 1:
                kept[-1].closed_at = cell.start
            continue
        kept.append(_Cell(pending + cell.text, cell.start, cell.span))
        pending = ""
    if pending:  # a "$" with no number after it is printed text all the same
        kept.append(_Cell(pending, cells[-1].start, cells[-1].span))
    return kept


def compact_grid(table: Tag) -> List[List[str]]:
    """The table's rows of printed cell texts, one column per HTML column that holds anything."""
    rows = [_join_fillers(_read_row(tr)) for tr in table.find_all("tr")]
    rows = [r for r in rows if r]
    use: Dict[int, int] = {}  # cells of width one, per column
    cover: Dict[int, int] = {}  # cells spanning several columns, per column covered
    for r in rows:
        for cell in r:
            if cell.span == 1:
                use[cell.start] = use.get(cell.start, 0) + 1
            else:
                for c in range(cell.start, cell.start + cell.span):
                    cover[c] = cover.get(c, 0) + 1

    def column_of(cell: _Cell) -> int:
        if cell.span == 1:
            if cell.closed_at is not None and use.get(cell.closed_at, 0) > use.get(cell.start, 0):
                return cell.closed_at
            return cell.start
        covered = range(cell.start, cell.start + cell.span)
        return max(covered, key=lambda c: (use.get(c, 0), cover.get(c, 0), -c))

    placed = [{column_of(cell): cell.text for cell in r} for r in rows]
    columns = sorted({c for r in placed for c in r})
    return [[r.get(c, "") for c in columns] for r in placed]
