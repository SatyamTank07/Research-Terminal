"""The moat results in the form a baseline keeps."""

from typing import Dict, Sequence, Tuple

from evals.judgement_baseline import BASELINES, Graded, by_name
from evals.moats.labels import COMPANY
from evals.moats.score import LEFT_ALONE, MISSED, RIGHT, WRONG, Result, score

BASELINE = BASELINES / "moats.json"
GOOD = {RIGHT: True, LEFT_ALONE: True, WRONG: False, MISSED: False}  # any other outcome is not scored


def graded(results: Sequence[Result]) -> Dict[str, Graded]:
    return by_name((f"{r.scope}, {r.moat}", Graded(r.outcome, GOOD.get(r.outcome))) for r in results)


def scores(results: Sequence[Result]) -> Dict[str, Tuple[int, int]]:
    found = {}
    for title, company in (("company", True), ("segments", False)):
        s = score([r for r in results if (r.scope == COMPANY) == company])
        found[f"{title}: reported moats that are right"] = (s.right, s.right + s.wrong)
        found[f"{title}: supported moats found"] = (s.right, s.right + s.missed)
        found[f"{title}: unsupported moats left alone"] = (s.left_alone, s.not_supported)
    return found
