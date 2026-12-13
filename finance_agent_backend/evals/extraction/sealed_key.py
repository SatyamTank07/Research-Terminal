"""The holdout's sealed answer key: one slice per filing, written by a fresh agent that reads the filing, merged here.

Each slice (`data/sealed/<TICKER>.json`) holds `ticker`, `fiscal_year`, `period_end`, `built_on` and one cell per graded
field: `field`, `value` (millions of $ or shares, like the SEC answer key) and `status`:
- agreed: the agent's reading of the printed statements matches the value the SEC tags give;
- decided: they disagreed and the agent decided from the printed evidence;
- unclear: the agent could not settle it (left out of the score, counted as UNCLEAR);
- not_in_filing: the filing does not report the field (graded as NO KEY).

The folder is gitignored and the session never opens it: errors name a slice file and the rule it breaks, never a value,
and the merge prints counts only.

Usage (inside the backend container):
    docker exec finance_agent python -m evals.extraction.sealed_key --merge
"""

import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from evals.extraction.field import SecAnswer

SEALED_DIR = Path(__file__).resolve().parents[2] / "data" / "sealed"
MERGED_KEY_NAME = "holdout_answer_key.json"
STATUSES = ("agreed", "decided", "unclear", "not_in_filing")
WITH_VALUE = ("agreed", "decided")


@dataclass(frozen=True)
class SealedCell:
    field: str
    value: Optional[float]
    status: str


FilingKey = Tuple[str, int]
SealedKey = Dict[FilingKey, Dict[str, SealedCell]]


def _field_names() -> Tuple[str, ...]:
    from evals.extraction.filing_check import GROUPS  # filing_check imports this module

    return tuple(field.name for fields in GROUPS.values() for field in fields)


def _holdout() -> Iterable[str]:
    from evals.ingest_eval_set import HOLDOUT

    return HOLDOUT


def _checked_slice(name: str, data: dict) -> Tuple[FilingKey, Dict[str, SealedCell]]:
    """The slice's filing and cells; a ValueError naming the file and the broken rule (never a value) when unsound."""
    # Never echo what the slice holds: a misplaced value would print. Only file names, cell positions and known fields.
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        raise ValueError(f"{name}: not a slice (an object with a list of cells)")
    ticker, fiscal_year = data.get("ticker"), data.get("fiscal_year")
    if ticker not in _holdout():
        raise ValueError(f"{name}: its ticker is not a holdout company")
    if not isinstance(fiscal_year, int):
        raise ValueError(f"{name}: fiscal_year must be a year")
    fields = _field_names()
    cells: Dict[str, SealedCell] = {}
    for position, cell in enumerate(data["cells"]):
        if not isinstance(cell, dict):
            raise ValueError(f"{name}: cell {position} is not an object")
        field, status, value = cell.get("field"), cell.get("status"), cell.get("value")
        if field not in fields:
            raise ValueError(f"{name}: cell {position} names an unknown field")
        if field in cells:
            raise ValueError(f"{name}: {field} is given twice")
        if status not in STATUSES:
            raise ValueError(f"{name}: {field} has an unknown status")
        if status in WITH_VALUE and not isinstance(value, (int, float)):
            raise ValueError(f"{name}: {field} is {status} but has no value")
        cells[field] = SealedCell(field, float(value) if status in WITH_VALUE else None, status)
    missing = [field for field in fields if field not in cells]
    if missing:
        raise ValueError(f"{name}: no cell for {', '.join(missing)}")
    return (ticker, fiscal_year), cells


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"{path.name}: not valid JSON") from None


def merge_slices(directory: Path = SEALED_DIR) -> Dict[str, int]:
    """Checks every slice in `directory` and writes the merged key there; returns counts (filings, cells by status)."""
    merged: Dict[FilingKey, dict] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name == MERGED_KEY_NAME:
            continue
        data = _read_json(path)
        key, _ = _checked_slice(path.name, data)
        if key in merged:
            raise ValueError(f"{path.name}: a second slice for {key[0]} {key[1]}")
        merged[key] = data
    (directory / MERGED_KEY_NAME).write_text(
        json.dumps({"merged_on": date.today().isoformat(), "slices": list(merged.values())}, indent=1) + "\n",
        encoding="utf-8")
    counts = {"filings": len(merged), **{status: 0 for status in STATUSES}}
    for data in merged.values():
        for cell in data["cells"]:
            counts[cell["status"]] += 1
    return counts


def load_sealed_key(path: Path = SEALED_DIR / MERGED_KEY_NAME) -> SealedKey:
    """The merged key: (ticker, fiscal year) -> field -> cell. A missing file raises FileNotFoundError."""
    if not path.exists():
        raise FileNotFoundError(f"no sealed key at {path}")
    data = _read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("slices"), list):
        raise ValueError(f"{path.name}: not a merged key (an object with a list of slices)")
    return dict(_checked_slice(path.name, piece) for piece in data["slices"])


def key_for_run(tickers: Iterable[str], path: Path = SEALED_DIR / MERGED_KEY_NAME) -> Optional[SealedKey]:
    """The sealed key when the run covers a holdout company, else None (the key is then never read)."""
    if not set(tickers) & set(_holdout()):
        return None
    try:
        return load_sealed_key(path)
    except FileNotFoundError:
        raise SystemExit(f"The holdout key not built yet: {path} is missing (the sealed agents write it, see "
                         "evals/extraction/sealed_key.py).") from None


def cells_for(key: SealedKey, ticker: str, fiscal_year: int) -> Dict[str, SealedCell]:
    """The sealed cells of one holdout filing; a stop naming only the filing when the key has none for it."""
    cells = key.get((ticker, fiscal_year))
    if cells is None:
        raise SystemExit(f"The sealed key has no answers for {ticker} {fiscal_year} (built before this filing was "
                         "ingested?); a holdout filing is never graded against the SEC recipes instead.")
    return cells


def sealed_answer(cell: SealedCell) -> Tuple[Optional[SecAnswer], bool]:
    """(the answer to grade against, whether the cell is unclear): a value for agreed / decided, none otherwise."""
    if cell.status in WITH_VALUE:
        return SecAnswer(cell.value, (), "sealed key"), False
    return None, cell.status == "unclear"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merge", action="store_true", help="check every slice and write the merged key")
    args = parser.parse_args()
    if not args.merge:
        parser.error("nothing to do: pass --merge")
    counts = merge_slices()
    print(", ".join(f"{name} {count}" for name, count in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
