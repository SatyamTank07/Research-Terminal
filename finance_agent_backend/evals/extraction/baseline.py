"""The extraction baseline: one saved scorecard run, and what changed in a later run against it.

The baseline holds every graded case (filing x field), not only the score: a fix that makes 5 cases PASS and
breaks 5 others leaves the score flat, and only the per-case diff shows it. It is committed, so every fix's PR
shows its score change, and the commit that saves it records the code that produced it.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from evals.extraction.compare import Band
from evals.extraction.score import Score, score

BASELINE_PATH = Path(__file__).resolve().parents[1] / "baselines" / "extraction.json"

# How bad a band is, to tell a FAIL that got worse from one that got better; NO KEY is not graded.
SEVERITY = {Band.PASS: 0, Band.MINOR: 1, Band.MAJOR: 2, Band.CRITICAL: 3}

CaseKey = Tuple[str, int, str]  # (ticker, fiscal year, field)


@dataclass(frozen=True)
class Case:
    """One field of one filing as graded: our value and the SEC answer in millions, the band, the % off."""

    ticker: str
    fiscal_year: int
    group: str
    field: str
    ours: Optional[float]
    sec: Optional[float]
    band: Band
    diff_pct: Optional[float]

    @property
    def key(self) -> CaseKey:
        return (self.ticker, self.fiscal_year, self.field)

    def label(self) -> str:
        return f"{self.ticker} {self.fiscal_year} {self.field}"


@dataclass(frozen=True)
class Baseline:
    """A saved run: the day it ran, the SEC answer key it was graded against, and every case."""

    run_on: str
    answer_key_downloaded: Dict[str, str]  # ticker -> day the SEC companyfacts file was downloaded
    answer_key_filings: Dict[str, Optional[str]]  # "TICKER FY" -> accession of the original 10-K graded against
    cases: Tuple[Case, ...]

    @property
    def score(self) -> Score:
        return score(case.band for case in self.cases)


def _round(value: Optional[float]) -> Optional[float]:
    # Float noise would show up as a changed line in the committed file.
    return None if value is None else round(value, 4)


def to_json(baseline: Baseline) -> str:
    """The file text: the summary keyed and indented, then one case per line so a git diff names the changed cases."""
    total = baseline.score
    header = {
        "run_on": baseline.run_on,
        "score": {"pct": _round(total.pct), "passed": total.passed, "graded": total.graded, "no_key": total.no_key,
                  "accepted": total.accepted},
        "answer_key_downloaded": baseline.answer_key_downloaded,
        "answer_key_filings": baseline.answer_key_filings,
    }
    head = json.dumps(header, indent=2)[:-2]  # drop the closing "\n}" to append the cases
    rows = []
    for case in baseline.cases:
        row = asdict(case)
        row.update(band=case.band.value, ours=_round(case.ours), sec=_round(case.sec), diff_pct=_round(case.diff_pct))
        rows.append("    " + json.dumps(row))
    return head + ',\n  "cases": [\n' + ",\n".join(rows) + "\n  ]\n}\n"


def from_json(text: str) -> Baseline:
    data = json.loads(text)
    cases = tuple(Case(**{**row, "band": Band(row["band"])}) for row in data["cases"])
    return Baseline(data["run_on"], data["answer_key_downloaded"], data["answer_key_filings"], cases)


def save(baseline: Baseline, path: Path = BASELINE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(baseline), encoding="utf-8")


def load(path: Path = BASELINE_PATH) -> Optional[Baseline]:
    return from_json(path.read_text(encoding="utf-8")) if path.exists() else None


@dataclass(frozen=True)
class Change:
    before: Optional[Case]
    after: Optional[Case]


@dataclass(frozen=True)
class Diff:
    """A run against the baseline, over the filings both cover (a `--ticker` run compares that company only).

    fixed: a FAIL that now PASSes. regressed: a PASS that now FAILs or is now ACCEPTED, or an ACCEPTED case that now
    FAILs (our value moved; what blocks a change). worse / better: a FAIL whose band moved. key_changed: a case that
    gained or lost its SEC answer, or whose accepted difference was added, or is gone because the case now PASSes.
    added / removed: a case only one run has.
    """

    before: Score
    after: Score
    fixed: Tuple[Change, ...]
    regressed: Tuple[Change, ...]
    worse: Tuple[Change, ...]
    better: Tuple[Change, ...]
    key_changed: Tuple[Change, ...]
    added: Tuple[Case, ...]
    removed: Tuple[Case, ...]


def diff(baseline: Baseline, current: Iterable[Case]) -> Diff:
    current = list(current)
    filings = {(case.ticker, case.fiscal_year) for case in current}
    before_by_key = {case.key: case for case in baseline.cases if (case.ticker, case.fiscal_year) in filings}
    after_keys = {case.key for case in current}

    fixed: List[Change] = []
    regressed: List[Change] = []
    worse: List[Change] = []
    better: List[Change] = []
    key_changed: List[Change] = []
    added: List[Case] = []
    for after in current:
        before = before_by_key.get(after.key)
        if before is None:
            added.append(after)
            continue
        if before.band == after.band:
            continue
        change = Change(before, after)
        if Band.ACCEPTED is after.band and before.band is Band.PASS:
            regressed.append(change)  # our value moved off the key onto an accepted alternative
        elif Band.ACCEPTED is before.band and after.band in SEVERITY and after.band is not Band.PASS:
            regressed.append(change)  # our value moved off the accepted alternative into a FAIL
        elif {Band.NO_KEY, Band.ACCEPTED} & {before.band, after.band}:
            key_changed.append(change)
        elif after.band is Band.PASS:
            fixed.append(change)
        elif before.band is Band.PASS:
            regressed.append(change)
        elif SEVERITY[after.band] > SEVERITY[before.band]:
            worse.append(change)
        else:
            better.append(change)
    removed = [case for key, case in before_by_key.items() if key not in after_keys]

    return Diff(
        before=score(case.band for case in before_by_key.values()),
        after=score(case.band for case in current),
        fixed=tuple(fixed),
        regressed=tuple(regressed),
        worse=tuple(worse),
        better=tuple(better),
        key_changed=tuple(key_changed),
        added=tuple(added),
        removed=tuple(removed),
    )
