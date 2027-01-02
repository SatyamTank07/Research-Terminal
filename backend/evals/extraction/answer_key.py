"""The eval and dev answer key: one reviewed slice per filing, frozen in git (`answer_key/<TICKER>_<FY>.json`).

The SEC's tagged facts are a draft, not the key: the tag recipes pick a wrong tag for some filers (a contract-revenue
tag instead of total revenues, a D&A tag narrower than the cash-flow add-back), and a few filers mis-tag. Every cell was
read against the printed statements and is kept with its source, the tags or rows it adds up, and, when decided or
unclear, the reason. The field rules the reviewers follow are in `answer_key/README.md`. The SEC recipes stay only as a
report-only drift check (`scorecard.py --key-drift`).

A slice is in the format `key_slice.py` describes; here every decided or unclear cell must give its reason.
"""

from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

from evals.extraction.key_slice import FilingCells, FilingKey, checked_slice, read_json

KEY_DIR = Path(__file__).resolve().parent / "answer_key"

AnswerKey = Dict[FilingKey, FilingCells]


def _key_companies() -> Iterable[str]:
    from evals.ingest_eval_set import DEV_SET, EVAL_SET

    return {*EVAL_SET, *DEV_SET}


def slice_name(ticker: str, fiscal_year: int) -> str:
    return f"{ticker}_{fiscal_year}.json"


def load_answer_key(directory: Path = KEY_DIR) -> AnswerKey:
    """Every slice in `directory`, checked: (ticker, fiscal year) -> field -> cell. A file named for another filing than
    the one it holds is refused."""
    key: AnswerKey = {}
    companies = _key_companies()
    for path in sorted(directory.glob("*.json")):
        filing, cells = checked_slice(path.name, read_json(path), companies, "eval or dev", reasons_required=True)
        if path.name != slice_name(*filing):
            raise ValueError(f"{path.name}: holds another filing than its name says")
        key[filing] = cells
    return key


@lru_cache(maxsize=1)
def _frozen_key() -> AnswerKey:
    return load_answer_key()


def key_cells(ticker: str, fiscal_year: int) -> Optional[FilingCells]:
    """The reviewed cells of one eval or dev filing, or None when no slice is written for it yet."""
    return _frozen_key().get((ticker, fiscal_year))
