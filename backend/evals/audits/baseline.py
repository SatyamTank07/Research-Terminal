"""The Auditor's one-offs, margins and warnings in the form a baseline keeps.

An item taken out is named by the labels it holds, not by the model's own words for it, which change from run to run.
"""

from typing import Dict, List, Optional, Sequence, Tuple

from evals.audits.flags import FALSE_ALARM, MISSED_WARNING, RIGHT_WARNING, RIGHTLY_SILENT, FlagResult
from evals.audits.one_offs import DUPLICATE, MIXED, RIGHT, WRONG, OneOffScore, Result
from evals.judgement_baseline import BASELINES, Graded, by_name

BASELINE = BASELINES / "audits.json"
TAXED_WRONGLY = "its tax not taken off"
GOOD_ITEM = {RIGHT: True, DUPLICATE: False, WRONG: False, MIXED: False}  # any other outcome is not scored
GOOD_FLAG = {RIGHT_WARNING: True, RIGHTLY_SILENT: True, FALSE_ALARM: False, MISSED_WARNING: False}


def graded(one_offs: Optional[OneOffScore], flags: Sequence[FlagResult]) -> Dict[str, Graded]:
    """One filing; `one_offs` None: they are not labelled for it."""
    found: List[Tuple[str, Graded]] = []
    if one_offs is not None:
        for labels, outcome, good in ((one_offs.found, "found", True), (one_offs.missed, "missed", False)):
            found += [(f"one-off FY{label.fiscal_year} {label.name}", Graded(outcome, good)) for label in labels]
        found += [(f"taken out FY{r.item.fiscal_year} {_held(r)}", _item(r)) for r in one_offs.results]
        for year in one_offs.margins:
            gap = None if year.gap is None else round(year.gap, 1) + 0.0
            found.append((f"normal operating margin FY{year.fiscal_year}", Graded("unknown", False) if gap is None else
                          Graded(f"{gap:+.1f} points from the key", gap == 0, abs(gap))))
    found += [(f"warning on {r.label.question}", Graded(r.outcome, GOOD_FLAG.get(r.outcome))) for r in flags]
    return by_name(found)


def _held(result: Result) -> str:
    return " + ".join(held.label for held in result.match.holds) or f"'{result.item.label}'"


def _item(result: Result) -> Graded:
    """A right item with a wrong amount, direction or place leaves the normal profit wrong, so it is no good outcome."""
    errors = [error.split(":", 1)[0] for error in result.errors]
    told = [result.outcome, *errors, *([TAXED_WRONGLY] if result.tax_error else [])]
    return Graded(", ".join(told), False if errors else GOOD_ITEM.get(result.outcome))


def scores(one_offs: Sequence[OneOffScore], flags: Sequence[FlagResult]) -> Dict[str, Tuple[int, int]]:
    results = [result for score in one_offs for result in score.results]
    right = [result for result in results if result.outcome == RIGHT]
    found, missed = (sum(len(getattr(score, part)) for score in one_offs) for part in ("found", "missed"))
    warned, alarms, silent = (sum(r.outcome == o for r in flags) for o in (RIGHT_WARNING, FALSE_ALARM, MISSED_WARNING))
    return {
        "one-offs that are not small, found": (found, found + missed),
        "items taken out that are one-offs": (len(right), len(results)),
        "right items with the right amount, direction and place": (sum(not r.errors for r in right), len(right)),
        "warnings given that are right": (warned, warned + alarms),
        "warnings needed that were given": (warned, warned + silent),
    }
