"""One filing's slice of a reviewed answer key, shared by the eval and dev key (answer_key.py) and the holdout's
sealed key (sealed_key.py).

A slice holds `ticker`, `fiscal_year`, `period_end` and one cell per field its key grades (all of them, unless a sealed
key was built for a few chosen ones): `field`, `value` (millions of $ or
shares, like the SEC answer key) and `status`:
- agreed: a reading of the printed statements matches the value the SEC tags give;
- decided: they disagreed, or no tag holds the value, and the printed evidence decided it;
- unclear: the filing does not settle it (left out of the score, counted as UNCLEAR);
- not_in_filing: the filing does not report the field (graded as NO KEY).

A cell may also carry `source` (tag, printed or derived), `basis` (the tags or printed rows the value adds up) and
`reason` (why a decided or unclear cell is what it is). Errors name the slice file and the rule it breaks, never a
value, so a sealed slice cannot leak through an error message.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Tuple

from evals.extraction.field import SecAnswer

STATUSES = ("agreed", "decided", "unclear", "not_in_filing")
WITH_VALUE = ("agreed", "decided")
SOURCES = ("tag", "printed", "derived")
NEEDS_REASON = ("decided", "unclear")


@dataclass(frozen=True)
class KeyCell:
    field: str
    value: Optional[float]
    status: str
    source: str = ""
    basis: str = ""
    reason: str = ""


FilingKey = Tuple[str, int]
FilingCells = Dict[str, KeyCell]


def field_names() -> Tuple[str, ...]:
    from evals.extraction.filing_check import GROUPS  # filing_check imports this module

    return tuple(field.name for fields in GROUPS.values() for field in fields)


def _text(name: str, cell: dict, key: str, position: int) -> str:
    value = cell.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"{name}: cell {position} has a {key} that is not text")
    return value


def checked_slice(name: str, data: object, tickers: Iterable[str], set_name: str,
                  reasons_required: bool = False, graded: Optional[Iterable[str]] = None
                  ) -> Tuple[FilingKey, FilingCells]:
    """The slice's filing and cells; a ValueError naming the file and the broken rule (never a value) when unsound.

    `tickers`: the companies this key may hold (`set_name` names them in the error). `reasons_required`: a decided or
    unclear cell must say why, and a value must name its source (the reviewed eval and dev key). `graded`: the fields the
    key grades (default: all); a slice holds exactly these.
    """
    # Never echo what the slice holds: a misplaced value would print. Only file names, cell positions and known fields.
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        raise ValueError(f"{name}: not a slice (an object with a list of cells)")
    ticker, fiscal_year = data.get("ticker"), data.get("fiscal_year")
    if ticker not in set(tickers):
        raise ValueError(f"{name}: its ticker is not a {set_name} company")
    if not isinstance(fiscal_year, int):
        raise ValueError(f"{name}: fiscal_year must be a year")
    fields = field_names() if graded is None else tuple(graded)
    cells: FilingCells = {}
    for position, cell in enumerate(data["cells"]):
        if not isinstance(cell, dict):
            raise ValueError(f"{name}: cell {position} is not an object")
        field, status, value = cell.get("field"), cell.get("status"), cell.get("value")
        if field not in fields:
            raise ValueError(f"{name}: cell {position} names an unknown field, or one this key does not grade")
        if field in cells:
            raise ValueError(f"{name}: {field} is given twice")
        if status not in STATUSES:
            raise ValueError(f"{name}: {field} has an unknown status")
        if status in WITH_VALUE and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"{name}: {field} is {status} but has no value")
        source, basis, reason = (_text(name, cell, key, position) for key in ("source", "basis", "reason"))
        if source and source not in SOURCES:
            raise ValueError(f"{name}: {field} has an unknown source")
        if reasons_required and status in NEEDS_REASON and not reason.strip():
            raise ValueError(f"{name}: {field} is {status} but gives no reason")
        if reasons_required and status in WITH_VALUE and not source:
            raise ValueError(f"{name}: {field} has a value but names no source")
        cells[field] = KeyCell(field, float(value) if status in WITH_VALUE else None, status, source, basis, reason)
    missing = [field for field in fields if field not in cells]
    if missing:
        raise ValueError(f"{name}: no cell for {', '.join(missing)}")
    return (ticker, fiscal_year), cells


def read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"{path.name}: not valid JSON") from None


def cell_answer(cell: KeyCell, note: str) -> Tuple[Optional[SecAnswer], bool]:
    """(the answer to grade against, whether the cell is unclear): a value for agreed / decided, none otherwise."""
    if cell.status in WITH_VALUE:
        return SecAnswer(cell.value, (), note), False
    return None, cell.status == "unclear"


KeyLookup = Callable[[str, int], Optional[FilingCells]]
