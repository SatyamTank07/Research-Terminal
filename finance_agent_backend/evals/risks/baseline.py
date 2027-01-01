"""The risk results in the form a baseline keeps.

A reported risk is named by its label, not by its title, which the model words anew in every run. A risk that is acceptable
or debatable may come and go without being better or worse.
"""

from typing import Dict, List, Sequence, Tuple

from evals.judgement_baseline import BASELINES, Graded, by_name
from evals.risks.score import DUPLICATE, GENERIC, RIGHT, FilingScore

BASELINE = BASELINES / "risks.json"


def graded(score: FilingScore) -> Dict[str, Graded]:
    found: List[Tuple[str, Graded]] = []
    for labels, outcome, good in ((score.found, "in the report", True), (score.missed, "missed", False)):
        found += [(f"top risk {label.name}", Graded(outcome, good)) for label in labels]
    for result in score.results:
        if result.outcome == RIGHT and result.label in score.found:
            continue  # named above
        name = f"'{result.risk.risk_title}'" if result.label is None else result.label.name
        found.append((f"reported {name}", Graded(result.outcome, False if result.outcome in (DUPLICATE, GENERIC) else None)))
    right = score.main_threat_is_right
    found.append(("main threat", Graded({True: "a top label", False: "not a top label", None: "not judged"}[right], right)))
    return by_name(found)


def scores(filings: Sequence[FilingScore]) -> Dict[str, Tuple[int, int]]:
    found, missed = (sum(len(getattr(score, part)) for score in filings) for part in ("found", "missed"))
    judged = [score.main_threat_is_right for score in filings if score.main_threat_is_right is not None]
    return {
        "top risks that are in the report": (found, found + missed),
        "reported risks that deserve their place": (
            sum(score.count(RIGHT) for score in filings), sum(len(score.results) for score in filings)),
        "main threats among the first top labels": (sum(judged), len(judged)),
    }
