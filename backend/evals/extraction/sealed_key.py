"""The holdout's sealed answer key: one slice per filing, written by a fresh agent that reads the filing, merged here.

Each slice (`data/sealed/<TICKER>.json`) is in the format `key_slice.py` describes, with the same statuses as the eval
and dev key; the agents follow the field rules in `evals/extraction/answer_key/README.md`.

A key may grade a few chosen fields only (`--fields`): every slice then holds exactly these, the merged key records them,
and a holdout run scores nothing else.

The folder is gitignored and the session never opens it: errors name a slice file and the rule it breaks, never a value,
and the merge prints counts only.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.extraction.sealed_key --merge [--fields accounts_receivable total_debt]
"""

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

from evals.extraction.field import SecAnswer
from evals.extraction.key_slice import (
    STATUSES, FilingCells, FilingKey, KeyCell, cell_answer, checked_slice, field_names, read_json,
)

SEALED_DIR = Path(__file__).resolve().parents[2] / "data" / "sealed"
MERGED_KEY_NAME = "holdout_answer_key.json"

SealedKey = Dict[FilingKey, FilingCells]


def _holdout() -> Iterable[str]:
    from evals.ingest_eval_set import HOLDOUT

    return HOLDOUT


def _checked_slice(name: str, data: object, graded: Sequence[str]) -> Tuple[FilingKey, FilingCells]:
    return checked_slice(name, data, _holdout(), "holdout", graded=graded)


def _known_fields(name: str, fields: object) -> Tuple[str, ...]:
    """The fields a key grades, in the scorecard's order; a ValueError when one is unknown or there is none."""
    if not isinstance(fields, (list, tuple)) or not fields or not set(fields) <= set(field_names()):
        raise ValueError(f"{name}: the fields to grade must be known extraction fields")
    return tuple(field for field in field_names() if field in fields)


def merge_slices(directory: Path = SEALED_DIR, fields: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Checks every slice in `directory` and writes the merged key there; returns counts (filings, cells by status).
    `fields`: the fields the key grades (default: all)."""
    graded = _known_fields("--fields", field_names() if fields is None else fields)
    merged: Dict[FilingKey, dict] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name == MERGED_KEY_NAME:
            continue
        data = read_json(path)
        key, _ = _checked_slice(path.name, data, graded)
        if key in merged:
            raise ValueError(f"{path.name}: a second slice for {key[0]} {key[1]}")
        merged[key] = data
    (directory / MERGED_KEY_NAME).write_text(
        json.dumps({"merged_on": date.today().isoformat(), "fields": graded, "slices": list(merged.values())}, indent=1)
        + "\n", encoding="utf-8")
    counts = {"filings": len(merged), **{status: 0 for status in STATUSES}}
    for data in merged.values():
        for cell in data["cells"]:
            counts[cell["status"]] += 1
    return counts


def load_sealed_key(path: Path = SEALED_DIR / MERGED_KEY_NAME) -> SealedKey:
    """The merged key: (ticker, fiscal year) -> field -> cell. A missing file raises FileNotFoundError."""
    if not path.exists():
        raise FileNotFoundError(f"no sealed key at {path}")
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("slices"), list):
        raise ValueError(f"{path.name}: not a merged key (an object with a list of slices)")
    graded = _known_fields(path.name, data.get("fields", field_names()))
    return dict(_checked_slice(path.name, piece, graded) for piece in data["slices"])


def key_for_run(tickers: Iterable[str], path: Path = SEALED_DIR / MERGED_KEY_NAME) -> Optional[SealedKey]:
    """The sealed key when the run covers a holdout company, else None (the key is then never read)."""
    if not set(tickers) & set(_holdout()):
        return None
    try:
        return load_sealed_key(path)
    except FileNotFoundError:
        raise SystemExit(f"The holdout key not built yet: {path} is missing (the sealed agents write it, see "
                         "evals/extraction/sealed_key.py).") from None


def cells_for(key: SealedKey, ticker: str, fiscal_year: int) -> FilingCells:
    """The sealed cells of one holdout filing; a stop naming only the filing when the key has none for it."""
    cells = key.get((ticker, fiscal_year))
    if cells is None:
        raise SystemExit(f"The sealed key has no answers for {ticker} {fiscal_year} (built before this filing was "
                         "ingested?); a holdout filing is never graded against the SEC recipes instead.")
    return cells


def sealed_answer(cell: KeyCell) -> Tuple[Optional[SecAnswer], bool]:
    """(the answer to grade against, whether the cell is unclear): a value for agreed / decided, none otherwise."""
    return cell_answer(cell, "sealed key")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merge", action="store_true", help="check every slice and write the merged key")
    parser.add_argument("--fields", nargs="+", choices=field_names(), metavar="FIELD",
                        help="the fields the key grades (default: all)")
    args = parser.parse_args()
    if not args.merge:
        parser.error("nothing to do: pass --merge")
    counts = merge_slices(fields=args.fields)
    print(", ".join(f"{name} {count}" for name, count in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
