"""The extraction layer score: the share of graded checks that PASS.

MINOR, MAJOR and CRITICAL all count as misses; NO KEY checks (no SEC fact to grade against) are left out.
"""

from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, Optional, Tuple

from evals.extraction.compare import Band


@dataclass(frozen=True)
class Score:
    passed: int
    graded: int  # every check but NO KEY
    no_key: int

    @property
    def pct(self) -> Optional[float]:
        return 100.0 * self.passed / self.graded if self.graded else None

    def __str__(self) -> str:
        pct = "-" if self.pct is None else f"{self.pct:.1f}%"
        return f"{pct} ({self.passed}/{self.graded} PASS, {self.no_key} NO KEY left out)"


def score(bands: Iterable[Band]) -> Score:
    bands = list(bands)
    no_key = sum(band is Band.NO_KEY for band in bands)
    return Score(passed=sum(band is Band.PASS for band in bands), graded=len(bands) - no_key, no_key=no_key)


def scores_by(cells: Iterable[Tuple[Hashable, Band]]) -> Dict[Hashable, Score]:
    """One score per key (company, field group, filing), keys in first-seen order."""
    grouped: Dict[Hashable, list] = {}
    for key, band in cells:
        grouped.setdefault(key, []).append(band)
    return {key: score(bands) for key, bands in grouped.items()}
