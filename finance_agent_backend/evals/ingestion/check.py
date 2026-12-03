"""One ingestion check of one stored 10-K, and the Layer 0 scores built from them.

Each check is PASS or FAIL. A filing counts as clean when every check on it passes; the layer reports the share of
clean filings plus one pass rate per check, so a single broken check does not hide which one it is.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CheckResult:
    check: str  # e.g. "period_end"
    passed: bool
    detail: str  # what was compared, or why it failed
    cell: Optional[str] = None  # what the scorecard grid shows; PASS / FAIL when not set

    @property
    def shown(self) -> str:
        return self.cell or ("PASS" if self.passed else "FAIL")


@dataclass(frozen=True)
class PassRate:
    passed: int
    checked: int

    @property
    def pct(self) -> Optional[float]:
        return 100.0 * self.passed / self.checked if self.checked else None

    def __str__(self) -> str:
        pct = "-" if self.pct is None else f"{self.pct:.1f}%"
        return f"{pct} ({self.passed}/{self.checked})"


def clean_filings(results: Sequence[Sequence[CheckResult]]) -> PassRate:
    """Filings whose every check passed, out of all filings checked."""
    return PassRate(sum(all(r.passed for r in checks) for checks in results), len(results))


def pass_rate_by_check(results: Iterable[Iterable[CheckResult]]) -> Dict[str, PassRate]:
    """One pass rate per check name, in first-seen order."""
    counts: Dict[str, List[int]] = {}
    for checks in results:
        for r in checks:
            tally = counts.setdefault(r.check, [0, 0])
            tally[0] += r.passed
            tally[1] += 1
    return {name: PassRate(passed, checked) for name, (passed, checked) in counts.items()}


def failures(labelled: Iterable[Tuple[str, Iterable[CheckResult]]]) -> List[str]:
    """'<filing> <check>: <detail>' for every failed check."""
    return [f"{label} {r.check}: {r.detail}" for label, checks in labelled for r in checks if not r.passed]
