"""Where the frozen answer key and the SEC tag recipes differ: a report, never part of the score.

The recipes (`sec_xbrl.py`, each field's tags or recipe) were the key before it was reviewed. A difference is either a
reviewed decision (the cell says why) or news: a key cell to look at again, or a recipe to fix.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from evals.extraction.compare import Band, grade
from evals.extraction.filing_check import GROUPS
from evals.extraction.key_slice import WITH_VALUE, FilingCells
from evals.extraction.sec_xbrl import original_filing, sec_answer


@dataclass(frozen=True)
class Drift:
    field: str
    key_value: Optional[float]
    status: str
    recipe_value: Optional[float]
    reason: str


def key_drift(cells: FilingCells, us_gaap: Dict[str, Any], period_end: str) -> List[Drift]:
    """Every field whose key value and recipe value are not within the PASS band (one missing counts as differing),
    graded against the year's original 10-K like the key."""
    accession = original_filing(us_gaap, period_end)
    drifts = []
    for fields in GROUPS.values():
        for field in fields:
            cell = cells[field.name]
            answer = sec_answer(us_gaap, field, period_end, accession)
            recipe = answer.value if answer else None
            key = cell.value if cell.status in WITH_VALUE else None
            if key is None and recipe is None:
                continue
            if key is not None and recipe is not None and grade(recipe, key).band is Band.PASS:
                continue
            drifts.append(Drift(field.name, key, cell.status, recipe, cell.reason))
    return drifts
