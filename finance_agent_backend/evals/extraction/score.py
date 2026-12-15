"""The extraction layer score: of the graded checks, the share correct (PASS), wrong (a value outside PASS: false
confidence) and gap (no value given: an honest gap).

NO KEY checks (a field the filing does not report) and UNCLEAR checks (a value the key could not settle from the
filing) are left out. A cell is a (band, our value) pair; our value None is a gap.
"""

from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, Optional, Tuple

from evals.extraction.compare import Band

Cell = Tuple[Band, Optional[float]]


@dataclass(frozen=True)
class Score:
    passed: int
    graded: int  # every check but NO KEY and UNCLEAR
    no_key: int
    unclear: int = 0
    gap: int = 0  # graded checks with no value from the extractor

    @property
    def wrong(self) -> int:
        return self.graded - self.passed - self.gap

    def _share(self, count: int) -> Optional[float]:
        return 100.0 * count / self.graded if self.graded else None

    @property
    def pct(self) -> Optional[float]:
        return self._share(self.passed)

    @property
    def wrong_pct(self) -> Optional[float]:
        return self._share(self.wrong)

    @property
    def gap_pct(self) -> Optional[float]:
        return self._share(self.gap)

    def __str__(self) -> str:
        def pct(value: Optional[float]) -> str:
            return "-" if value is None else f"{value:.1f}%"
        unclear = f", {self.unclear} UNCLEAR" if self.unclear else ""
        return (f"{pct(self.pct)} ({self.passed}/{self.graded} PASS; wrong {pct(self.wrong_pct)}, "
                f"gap {pct(self.gap_pct)}; {self.no_key} NO KEY{unclear} left out)")


def score(cells: Iterable[Cell]) -> Score:
    cells = list(cells)
    no_key = sum(band is Band.NO_KEY for band, _ in cells)
    unclear = sum(band is Band.UNCLEAR for band, _ in cells)
    graded = [(band, ours) for band, ours in cells if band not in (Band.NO_KEY, Band.UNCLEAR)]
    return Score(passed=sum(band is Band.PASS for band, _ in graded), graded=len(graded), no_key=no_key,
                 unclear=unclear, gap=sum(ours is None for _, ours in graded))


def scores_by(cells: Iterable[Tuple[Hashable, Band, Optional[float]]]) -> Dict[Hashable, Score]:
    """One score per key (company, field group, filing), keys in first-seen order."""
    grouped: Dict[Hashable, list] = {}
    for key, band, ours in cells:
        grouped.setdefault(key, []).append((band, ours))
    return {key: score(group) for key, group in grouped.items()}
