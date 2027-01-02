"""The ingestion baseline: one saved Layer 0 scorecard run, and what changed in a later run against it.

The baseline holds every check of every filing (filing x check: its state and the grid cell it showed) and every
wrong table number of step 18, not only the score: a fix that makes CVX clean and breaks PG leaves the score flat, and
a check at 99.6% can lose three more numbers and still pass; only the per-case and per-row diff shows either. It is
committed, so every fix's PR shows its change, and the commit that saves it records the code that produced it.
"""

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from evals.ingestion.check import CheckResult, PassRate, clean_filings

BASELINE_PATH = Path(__file__).resolve().parents[1] / "baselines" / "ingestion.json"

PASS, FAIL, UNVERIFIED = "PASS", "FAIL", "UNVERIFIED"
NO_HTML = "NO HTML"
_SHARE = re.compile(r"(\d+(?:\.\d+)?)%")

CaseKey = Tuple[str, int, str]  # (ticker, fiscal year, check)
WrongKey = Tuple[str, int, int, str, str]  # (ticker, fiscal year, HTML table, row, reason)


@dataclass(frozen=True)
class Case:
    """One check of one filing as graded: PASS / FAIL / UNVERIFIED and what the grid showed ("98.9%", "SPLIT 100%")."""

    ticker: str
    fiscal_year: int
    check: str
    state: str
    shown: str

    @property
    def key(self) -> CaseKey:
        return (self.ticker, self.fiscal_year, self.check)

    @property
    def share(self) -> Optional[float]:
        """The % the cell shows, when it shows one."""
        found = _SHARE.search(self.shown)
        return float(found.group(1)) if found else None

    def label(self) -> str:
        return f"{self.ticker} {self.fiscal_year} {self.check}"

    @classmethod
    def of(cls, ticker: str, fiscal_year: int, result: CheckResult) -> "Case":
        state = UNVERIFIED if not result.verified else (PASS if result.passed else FAIL)
        return cls(ticker, fiscal_year, result.check, state, result.shown)


@dataclass(frozen=True)
class Wrong:
    """One wrong-number row of step 18: the HTML table and row, the reason, where it is stored, the numbers."""

    ticker: str
    fiscal_year: int
    html_table: int
    row: str
    reason: str
    stored_in: str
    values: Tuple[float, ...]

    @property
    def key(self) -> WrongKey:
        return (self.ticker, self.fiscal_year, self.html_table, self.row, self.reason)

    def label(self) -> str:
        values = ", ".join(f"{v:,g}" for v in self.values)
        return f"{self.ticker} {self.fiscal_year} {self.stored_in} / {self.row}: {self.reason}" + (f" ({values})" if values else "")


@dataclass(frozen=True)
class Baseline:
    """A saved run: the day it ran, the SEC index and HTML it was graded against, every case and wrong row."""

    run_on: str
    sec_index_downloaded: Dict[str, str]  # ticker -> day the SEC filing index was downloaded
    filings: Dict[str, Dict[str, Optional[str]]]  # "TICKER FY" -> {"accession": ..., "html": file name}
    cases: Tuple[Case, ...]
    wrong: Tuple[Wrong, ...]

    @property
    def score(self) -> PassRate:
        return layer_score(self.cases)


def layer_score(cases: Iterable[Case]) -> PassRate:
    """Filings whose every verified check passed (as `check.clean_filings`)."""
    by_filing: Dict[Tuple[str, int], List[CheckResult]] = {}
    for case in cases:
        passed = None if case.state == UNVERIFIED else case.state == PASS
        by_filing.setdefault((case.ticker, case.fiscal_year), []).append(CheckResult(case.check, passed, ""))
    return clean_filings(list(by_filing.values()))


def to_json(baseline: Baseline) -> str:
    """The file text: the summary keyed and indented, then one case and one wrong row per line, so a git diff names
    what changed."""
    total = baseline.score
    header = {
        "run_on": baseline.run_on,
        "score": {"pct": None if total.pct is None else round(total.pct, 4), "clean": total.passed, "filings": total.checked,
                  "unverified": total.unverified},
        "sec_index_downloaded": baseline.sec_index_downloaded,
        "filings": baseline.filings,
    }
    head = json.dumps(header, indent=2)[:-2]  # drop the closing "\n}" to append the rows

    def rows(items) -> str:
        return ",\n".join("    " + json.dumps(asdict(item), ensure_ascii=False) for item in items)

    return head + ',\n  "cases": [\n' + rows(baseline.cases) + '\n  ],\n  "wrong": [\n' + rows(baseline.wrong) + "\n  ]\n}\n"


def from_json(text: str) -> Baseline:
    data = json.loads(text)
    cases = tuple(Case(**row) for row in data["cases"])
    wrong = tuple(Wrong(**{**row, "values": tuple(row["values"])}) for row in data["wrong"])
    return Baseline(data["run_on"], data["sec_index_downloaded"], data["filings"], cases, wrong)


def save(baseline: Baseline, path: Path = BASELINE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(baseline), encoding="utf-8")


def load(path: Path = BASELINE_PATH) -> Optional[Baseline]:
    return from_json(path.read_text(encoding="utf-8")) if path.exists() else None


@dataclass(frozen=True)
class Change:
    before: Case
    after: Case

    def line(self) -> str:
        return f"{self.after.label()}: {self.before.state} {self.before.shown} -> {self.after.state} {self.after.shown}"


@dataclass(frozen=True)
class Diff:
    """A run against the baseline, over the filings both cover (a `--ticker` run compares that company only).

    fixed: FAIL -> PASS. regressed: PASS -> FAIL (what blocks a change). better / worse: still FAIL, its % moved.
    changed: still FAIL, the cell changed with no % to compare ("NONE" -> "WRONG 2%"). key_changed: to or from
    UNVERIFIED or NO HTML. added / removed: a case only one run has. new_wrong / gone_wrong: step-18 wrong rows only
    the current / only the saved run has (a row's numbers changing under the same reason is not listed).
    """

    before: PassRate
    after: PassRate
    fixed: Tuple[Change, ...]
    regressed: Tuple[Change, ...]
    better: Tuple[Change, ...]
    worse: Tuple[Change, ...]
    changed: Tuple[Change, ...]
    key_changed: Tuple[Change, ...]
    added: Tuple[Case, ...]
    removed: Tuple[Case, ...]
    new_wrong: Tuple[Wrong, ...]
    gone_wrong: Tuple[Wrong, ...]


def _unkeyed(case: Case) -> bool:
    return case.state == UNVERIFIED or case.shown == NO_HTML


def _only_in(rows: Sequence[Wrong], others: Sequence[Wrong]) -> Tuple[Wrong, ...]:
    """The rows of `rows` not matched by one of `others`, repeats counted."""
    left = Counter(w.key for w in others)
    out = []
    for w in rows:
        if left[w.key]:
            left[w.key] -= 1
        else:
            out.append(w)
    return tuple(out)


def diff(baseline: Baseline, current_cases: Iterable[Case], current_wrong: Iterable[Wrong]) -> Diff:
    current_cases, current_wrong = list(current_cases), list(current_wrong)
    filings = {(case.ticker, case.fiscal_year) for case in current_cases}
    before_by_key = {case.key: case for case in baseline.cases if (case.ticker, case.fiscal_year) in filings}
    after_keys = {case.key for case in current_cases}

    groups: Dict[str, List[Change]] = {name: [] for name in ("fixed", "regressed", "better", "worse", "changed", "key_changed")}
    added: List[Case] = []
    for after in current_cases:
        before = before_by_key.get(after.key)
        if before is None:
            added.append(after)
            continue
        if (before.state, before.shown) == (after.state, after.shown):
            continue
        change = Change(before, after)
        if _unkeyed(before) or _unkeyed(after):
            groups["key_changed"].append(change)
        elif before.state == FAIL and after.state == PASS:
            groups["fixed"].append(change)
        elif before.state == PASS and after.state == FAIL:
            groups["regressed"].append(change)
        elif before.state == FAIL:
            if before.share is not None and after.share is not None and before.share != after.share:
                groups["better" if after.share > before.share else "worse"].append(change)
            else:
                groups["changed"].append(change)
        # PASS -> PASS with another cell: not a change of grade; a lost step-18 number shows as a new wrong row
    removed = [case for key, case in before_by_key.items() if key not in after_keys]
    saved_wrong = [w for w in baseline.wrong if (w.ticker, w.fiscal_year) in filings]

    return Diff(
        before=layer_score(before_by_key.values()),
        after=layer_score(current_cases),
        added=tuple(added),
        removed=tuple(removed),
        new_wrong=_only_in(current_wrong, saved_wrong),
        gone_wrong=_only_in(saved_wrong, current_wrong),
        **{name: tuple(changes) for name, changes in groups.items()},
    )
