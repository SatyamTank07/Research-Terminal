"""Joins the runs of each case and counts them against the pass marks; and what a baseline keeps."""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

from evals.routing.grade import FIELDS, RIGHT, WARNED, WRONG, FieldGrade

PASS_MARKS: Mapping[str, float] = {"company": 1.0, "year": 1.0, "route": 0.95, "inputs": 0.95}
_BAD_TO_GOOD = (WRONG, WARNED, RIGHT)
Grades = Mapping[str, FieldGrade]


def worst_of(runs: Sequence[Grades]) -> Dict[str, FieldGrade]:
    """A case is only as good as its worst run: a user gets one run, not the best of three."""
    joined: Dict[str, FieldGrade] = {}
    for name in FIELDS:
        graded = [run[name] for run in runs if name in run]
        if graded:
            joined[name] = min(graded, key=lambda grade: _BAD_TO_GOOD.index(grade.verdict))
    return joined


@dataclass(frozen=True)
class FieldScore:
    field: str
    graded: int
    right: int
    wrong: int  # the rest were ignored with a warning, which only inputs can be

    @property
    def share(self) -> float:
        return self.right / self.graded if self.graded else 0.0

    @property
    def passed(self) -> bool:
        """Inputs also need zero wrong ones: a value dropped in silence gives a fair value the user did not ask for."""
        return self.graded > 0 and self.share >= PASS_MARKS[self.field] and (self.field != "inputs" or self.wrong == 0)

    def describe(self) -> str:
        mark = f"needs {PASS_MARKS[self.field]:.0%}" + (" and none wrong" if self.field == "inputs" else "")
        warned = self.graded - self.right - self.wrong
        return (f"{self.field:<8} {self.right} of {self.graded} right ({self.share:.1%}), {self.wrong} wrong"
                + (f", {warned} ignored with a warning" if warned else "")
                + f"  {'PASS' if self.passed else 'FAIL'} ({mark})")


def score(cases: Mapping[str, Grades]) -> List[FieldScore]:
    scores = []
    for name in FIELDS:
        verdicts = [grades[name].verdict for grades in cases.values() if name in grades]
        scores.append(FieldScore(name, len(verdicts), verdicts.count(RIGHT), verdicts.count(WRONG)))
    return scores


def misses(cases: Mapping[str, Grades]) -> Dict[str, Dict[str, str]]:
    found = {case_id: {name: grade.detail for name, grade in grades.items() if grade.verdict != RIGHT}
             for case_id, grades in cases.items()}
    return {case_id: fields for case_id, fields in found.items() if fields}


def to_baseline(cases: Mapping[str, Grades], model: str, runs: int) -> Dict[str, Any]:
    return {
        "model": model, "runs": runs, "cases": len(cases),
        "scores": {s.field: {"graded": s.graded, "right": s.right, "wrong": s.wrong} for s in score(cases)},
        "misses": misses(cases),
    }


def changes(cases: Mapping[str, Grades], baseline: Mapping[str, Any]) -> List[str]:
    """Fields that turned right or stopped being right since the baseline, for the cases graded now."""
    before = {(case_id, name) for case_id, fields in baseline["misses"].items() for name in fields}
    now = {(case_id, name) for case_id, fields in misses(cases).items() for name in fields}
    fixed = sorted(key for key in before - now if key[0] in cases)
    return [f"NEW MISS {case_id} {name}" for case_id, name in sorted(now - before)] + [
        f"FIXED {case_id} {name}" for case_id, name in fixed]
