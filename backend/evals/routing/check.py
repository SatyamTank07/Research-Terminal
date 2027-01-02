"""Checks a case file without showing a message: only ids, field names and counts are printed.

Free and offline. A case is refused when its expected answer cannot be reached even by a faultless routing call, when
it repeats another case, or when it is copied from one of the prompts.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.routing.check            # the sealed set
    docker exec research_terminal_backend python -m evals.routing.check --years    # the sealed set about years
    docker exec research_terminal_backend python -m evals.routing.check --open     # the open set
"""

import argparse
import logging
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import List, Sequence

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.supervisor import SupervisorExtraction
from app.agents.specialized.supervisor.modules.filing_resolution import YearReference
from app.agents.specialized.supervisor.modules.query_intent import TOPIC_REPORT
from evals.routing.cases import (
    ASKS_COMPANY,
    ASKS_INPUT,
    COMPARISON,
    GENERAL,
    HELP,
    NOT_COVERED,
    REPORTS,
    SEALED_CASES,
    SEALED_YEAR_CASES,
    Case,
    load_cases,
)
from evals.routing.grade import RIGHT, grade_case
from evals.routing.play import play, reads_nothing
from evals.routing.world import CATALOG, CHATS

SEALED_PER_GROUP = {"company": 5, "year": 5, "inputs": 6, "follow_up": 5, "route": 4}
YEARS_PER_GROUP = {"year": 15}
ALMOST_THE_SAME = 0.9  # share of matching characters
MIN_WORDS_TO_COMPARE = 3  # "hi" or a bare company name may repeat
YEAR_NOT_HELD = 2001


def perfect_labels(case: Case) -> SupervisorExtraction:
    """What a faultless routing call would return for the case."""
    route = case.route[0]
    topics = {report: topic for topic, report in TOPIC_REPORT.items()}
    kind, topic, year = "company_question", "whole_company", None
    if route in REPORTS:
        kind, topic, year = "new_analysis", topics[route], YEAR_NOT_HELD if case.asked_year_missing else case.year
    elif route == ASKS_INPUT:
        kind, topic = "new_analysis", "valuation"
    elif route == ASKS_COMPANY:
        kind = "new_analysis"
    elif route == NOT_COVERED:
        topic = "other"
    elif route in (GENERAL, HELP):
        kind, topic = "general_question" if route == GENERAL else "greeting_or_help", "other"
    return SupervisorExtraction(
        kind=kind, topic=topic, extracted_ticker=case.company, extracted_year=year,
        sets_valuation_input=route == ASKS_INPUT, compares_companies=route == COMPARISON)


def perfect_year(case: Case) -> YearReference:
    """What a faultless reading of the year would return."""
    if case.route[0] not in REPORTS:
        return YearReference(used_for="other", counted_from="none")
    asked = YEAR_NOT_HELD if case.asked_year_missing else case.year
    return YearReference(used_for="which_report", counted_from="newest", years_back=CATALOG[case.company][1][0] - asked)


def problems(cases: Sequence[Case], others: Sequence[Case] = ()) -> List[str]:
    """What is wrong with the cases, by id. Inputs are left out: whether the code reads them is what the eval measures."""
    prompt = " ".join(_words(text) for text in (
        render_prompt("supervisor", "prompt_supervisor.j2", active_session=CHATS["apple"].session),
        render_prompt("supervisor", "read_inputs.j2", message=""),
        render_prompt("supervisor", "read_year.j2", message="", year_in_use=2025)))
    found: List[str] = []
    seen = [(other.id, _words(other.text)) for other in others]
    for case in cases:
        grades = grade_case(case, play(
            case, perfect_labels(case), reads_nothing, lambda prompt, case=case: perfect_year(case)))
        found += [f"{case.id}: expected {name} cannot be reached on the desk" for name, grade in grades.items()
                  if name != "inputs" and grade.verdict != RIGHT]
        words = _words(case.text)
        if len(words.split()) >= MIN_WORDS_TO_COMPARE:
            if f" {words} " in f" {prompt} ":
                found.append(f"{case.id}: copied from a prompt")
            found += [f"{case.id}: almost the same message as {other}" for other, text in seen
                      if SequenceMatcher(None, words, text).ratio() >= ALMOST_THE_SAME]
        seen.append((case.id, words))
    return found


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9%.]*[a-z0-9%]", text.lower()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--open", action="store_true", help="check the open set instead of the sealed one")
    parser.add_argument("--years", action="store_true", help="check the sealed set about years")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)  # the Supervisor logs the message it routes

    open_cases = load_cases()
    if args.open:
        cases, others, expected = open_cases, [], None
    elif args.years:
        cases, others, expected = load_cases(SEALED_YEAR_CASES), [*open_cases, *load_cases(SEALED_CASES)], YEARS_PER_GROUP
    else:
        cases, others, expected = load_cases(SEALED_CASES), open_cases, SEALED_PER_GROUP
    found = problems(cases, others)
    groups = Counter(case.group for case in cases)
    if expected and dict(groups) != expected:
        found.append(f"groups are {dict(groups)}, expected {expected}")
    print(f"{len(cases)} cases: " + ", ".join(f"{group} {count}" for group, count in groups.items()))
    print("\n".join(found) if found else "No problems found.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
