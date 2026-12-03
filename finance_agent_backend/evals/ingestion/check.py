"""One ingestion check of one stored 10-K, and the Layer 0 scores built from them.

Each check is PASS, FAIL or UNVERIFIED (no answer key to compare against, e.g. no heading for the item in the HTML:
neither a pass nor a fail, so it is left out of every score and listed on its own). A filing counts as clean when
every verified check on it passes; the layer reports the share of clean filings plus one pass rate per check, so a
single broken check does not hide which one it is.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CheckResult:
    check: str  # e.g. "period_end"
    passed: Optional[bool]  # None = unverified
    detail: str  # what was compared, or why it failed
    cell: Optional[str] = None  # what the scorecard grid shows; PASS / FAIL / UNVERIFIED when not set

    @property
    def verified(self) -> bool:
        return self.passed is not None

    @property
    def shown(self) -> str:
        if self.cell:
            return self.cell
        return "UNVERIFIED" if not self.verified else ("PASS" if self.passed else "FAIL")


@dataclass(frozen=True)
class PassRate:
    passed: int
    checked: int
    unverified: int = 0  # left out of `checked`

    @property
    def pct(self) -> Optional[float]:
        return 100.0 * self.passed / self.checked if self.checked else None

    def __str__(self) -> str:
        pct = "-" if self.pct is None else f"{self.pct:.1f}%"
        return f"{pct} ({self.passed}/{self.checked})" + (f", {self.unverified} unverified" if self.unverified else "")


def clean_filings(results: Sequence[Sequence[CheckResult]]) -> PassRate:
    """Filings whose every verified check passed, out of the filings with at least one verified check."""
    verified = [[r for r in checks if r.verified] for checks in results]
    judged = [checks for checks in verified if checks]
    return PassRate(sum(all(r.passed for r in checks) for checks in judged), len(judged), len(results) - len(judged))


def pass_rate_by_check(results: Iterable[Iterable[CheckResult]]) -> Dict[str, PassRate]:
    """One pass rate per check name, in first-seen order; unverified results are counted apart."""
    counts: Dict[str, List[int]] = {}
    for checks in results:
        for r in checks:
            tally = counts.setdefault(r.check, [0, 0, 0])
            if r.verified:
                tally[0] += r.passed
                tally[1] += 1
            else:
                tally[2] += 1
    return {name: PassRate(passed, checked, unverified) for name, (passed, checked, unverified) in counts.items()}


def _listed(labelled: Iterable[Tuple[str, Iterable[CheckResult]]], keep) -> List[str]:
    return [f"{label} {r.check}: {r.detail}" for label, checks in labelled for r in checks if keep(r)]


def failures(labelled: Iterable[Tuple[str, Iterable[CheckResult]]]) -> List[str]:
    """'<filing> <check>: <detail>' for every failed check."""
    return _listed(labelled, lambda r: r.passed is False)


def unverified(labelled: Iterable[Tuple[str, Iterable[CheckResult]]]) -> List[str]:
    """'<filing> <check>: <detail>' for every unverified check."""
    return _listed(labelled, lambda r: not r.verified)
