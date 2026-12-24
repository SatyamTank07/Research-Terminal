"""Grades company, year, route and valuation inputs apart, so a score says which decision is weak.

A field is graded only on the cases where it matters. A company or year is not graded when the message was not sent to a
filing at all: that is the route's mistake, and it is counted there.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from app.agents.specialized.supervisor import SESSION_KEY
from evals.routing.cases import ASKS_COMPANY, ASKS_INPUT, Case
from evals.routing.play import Outcome
from evals.routing.world import CHATS

FIELDS = ("company", "year", "route", "inputs")
RIGHT, WARNED, WRONG = "right", "ignored with a warning", "wrong"
# How the app's own warning starts for an input it refuses. It has none for a share price.
WARNINGS = {"wacc": "Ignored discount rate", "terminal_growth": "Ignored terminal growth", "beta": "Ignored beta"}


@dataclass(frozen=True)
class FieldGrade:
    verdict: str
    detail: str = ""


def grade_case(case: Case, outcome: Outcome) -> Dict[str, FieldGrade]:
    """The graded fields only; `detail` says what the user got and what was right."""
    grades = {
        "company": _company(case, outcome),
        "year": _year(case, outcome),
        "route": _verdict(outcome.route in case.route, outcome.route, " or ".join(case.route)),
        "inputs": _inputs(case, outcome),
    }
    return {name: grade for name, grade in grades.items() if grade is not None}


def _verdict(right: bool, got: object, expected: object) -> FieldGrade:
    return FieldGrade(RIGHT) if right else FieldGrade(WRONG, f"{got}, expected {expected}")


def _company(case: Case, outcome: Outcome) -> Optional[FieldGrade]:
    if case.company is None or (outcome.company is None and outcome.route != ASKS_COMPANY):
        return None
    return _verdict(outcome.company == case.company, outcome.company, case.company)


def _year(case: Case, outcome: Outcome) -> Optional[FieldGrade]:
    """The right 10-K, and the user is told exactly when it is not the year they asked for."""
    if case.year is None or outcome.year is None:
        return None
    return _verdict(
        (outcome.year, outcome.told_year_missing) == (case.year, case.asked_year_missing),
        _year_words(outcome.year, outcome.told_year_missing), _year_words(case.year, case.asked_year_missing))


def _year_words(year: int, asked_year_missing: bool) -> str:
    return f"FY{year}" + (" standing in for a missing year" if asked_year_missing else "")


def _inputs(case: Case, outcome: Outcome) -> Optional[FieldGrade]:
    """Wrong = another value than the user's, one they never set, or theirs dropped without a word.

    When the app asks for the number instead, the user knows it was not used: that counts as a warning, not as right.
    """
    expected, got = dict(case.inputs or {}), dict(outcome.inputs)
    if case.inputs is None and not got:
        return None
    earlier = CHATS[case.chat].session.get(SESSION_KEY) or {}
    problems: List[str] = []
    warned: List[str] = []
    for name in sorted({*expected, *got, *case.warn}):
        told = name in WARNINGS and any(note.startswith(WARNINGS[name]) for note in outcome.notes)
        if name in got and name in expected and math.isclose(got[name], expected[name], abs_tol=1e-9):
            continue
        if outcome.route == ASKS_INPUT and got.get(name) == earlier.get(name):
            warned.append(f"{name} not read, asked for")
        elif name in got:
            problems.append(f"{name} {got[name]:g}, expected {expected.get(name, 'none')}")
        elif name in case.warn:
            if not told:
                problems.append(f"{name} refused without a warning")
        elif told:
            warned.append(f"{name} {expected[name]:g} refused with a warning")
        else:
            problems.append(f"{name} {expected[name]:g} ignored without a warning")
    if problems:
        return FieldGrade(WRONG, "; ".join(problems + warned))
    return FieldGrade(WARNED, "; ".join(warned)) if warned else FieldGrade(RIGHT)
