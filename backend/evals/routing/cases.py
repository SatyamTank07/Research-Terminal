"""One graded chat message and what the user must get, read from a JSON file (one case per line).

Errors name the case by its id only, so checking a sealed file never prints a message.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from evals.routing.world import CHATS

OPEN_CASES = Path(__file__).parent / "open_cases.json"
# Never read while the router is being changed. Each set is scored once; after that it is no independent test any more.
SEALED_CASES = Path(__file__).parent / "sealed_cases.json"  # scored 2026-12-24
SEALED_YEAR_CASES = Path(__file__).parent / "sealed_year_cases.json"  # which year's 10-K only

GROUPS = ("company", "year", "inputs", "follow_up", "route")
REPORTS = ("full_10k_report", "dcf_valuation_only", "financial_audit_only", "business_moat_only", "risk_factors_only")
FROM_SAVED = "answer_from_saved_report"
ASKS_COMPANY, NOT_HELD, NOT_COVERED = "asks_which_company", "company_not_held", "no_report_covers_it"
ASKS_INPUT = "asks_for_the_input"
COMPARISON, GENERAL, HELP = "comparison_refused", "general_answer", "help"
ON_A_FILING = (*REPORTS, FROM_SAVED)
ROUTES = (*ON_A_FILING, ASKS_COMPANY, ASKS_INPUT, NOT_HELD, NOT_COVERED, COMPARISON, GENERAL, HELP)
ABOUT_A_COMPANY = (*ON_A_FILING, ASKS_INPUT, NOT_HELD, NOT_COVERED)
INPUTS = ("wacc", "terminal_growth", "beta", "share_price")


@dataclass(frozen=True)
class Case:
    """`route`: what the user may get (more than one only when both serve them equally).

    `year`: the fiscal year of the 10-K or saved report used. `asked_year_missing`: the user named a year we do not
    hold, so `year` is the latest one and the user must be told. `inputs`: every valuation input the chat must remember
    after the message (rates as decimals, {} = none); None = the message has nothing to do with inputs. `warn`: inputs
    that must be refused with a warning because the value is not plausible.
    """

    id: str
    group: str
    text: str
    route: Tuple[str, ...]
    chat: str = "new"
    company: Optional[str] = None
    year: Optional[int] = None
    asked_year_missing: bool = False
    inputs: Optional[Mapping[str, float]] = None
    warn: Tuple[str, ...] = ()


def history(case: Case) -> List[Dict[str, str]]:
    """The chat as the Supervisor receives it, ending with the graded message."""
    earlier = CHATS[case.chat].earlier
    turns = [{"role": "user" if n % 2 == 0 else "assistant", "content": text} for n, text in enumerate(earlier)]
    return [*turns, {"role": "user", "content": case.text}]


def load_cases(path: Path = OPEN_CASES) -> List[Case]:
    cases = [_read(raw, n) for n, raw in enumerate(json.loads(path.read_text(encoding="utf-8")), start=1)]
    ids = [case.id for case in cases]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"{path.name}: ids used twice: {', '.join(repeated)}")
    return cases


def _read(raw: Dict[str, Any], number: int) -> Case:
    name = raw.get("id") or f"case number {number}"
    try:
        case = Case(**{**raw, "route": tuple(raw["route"]), "warn": tuple(raw.get("warn", ()))})
    except (KeyError, TypeError) as e:
        raise ValueError(f"{name}: a field is missing or unknown") from e
    problems = _problems(case)
    if problems:
        raise ValueError(f"{name}: {'; '.join(problems)}")
    return case


def _problems(case: Case) -> List[str]:
    problems = []
    if case.group not in GROUPS:
        problems.append("unknown group")
    if case.chat not in CHATS:
        problems.append("unknown chat")
    if not case.route or set(case.route) - set(ROUTES):
        problems.append("unknown route")
    if (case.company is not None) != any(route in ABOUT_A_COMPANY for route in case.route):
        problems.append("a company is needed for a route about one, and only then")
    if (case.year is not None) != any(route in ON_A_FILING for route in case.route):
        problems.append("a year is needed for a report or saved report, and only then")
    if {*(case.inputs or {}), *case.warn} - set(INPUTS):
        problems.append("unknown valuation input")
    if case.warn and case.inputs is None:
        problems.append("`warn` needs `inputs`")
    return problems
