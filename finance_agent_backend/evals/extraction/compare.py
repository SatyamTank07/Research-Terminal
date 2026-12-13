"""Grades one extracted value against the SEC answer key: PASS / MINOR / MAJOR / CRITICAL, or NO KEY."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

# Upper bound of each band on the absolute % difference; above MAJOR is CRITICAL.
PASS_PCT = 0.5  # rounding in "$ millions" tables
MINOR_PCT = 2.0  # a small row mix-up
MAJOR_PCT = 10.0  # a missed or extra line

# A table read in the wrong unit lands near x1,000 or 1/1,000 of the answer.
SCALE_FACTOR = 1_000
SCALE_TOLERANCE = 0.02


class Band(Enum):
    PASS = "PASS"
    MINOR = "MINOR"
    MAJOR = "MAJOR"
    CRITICAL = "CRITICAL"
    NO_KEY = "NO KEY"  # the SEC has no fact under the field's tags: a gap in the answer key, left out of the score
    ACCEPTED = "ACCEPTED"  # a reviewed definition difference (evals/extraction/accepted.py), left out of the score
    UNCLEAR = "UNCLEAR"  # a holdout value the sealed key could not settle (evals/extraction/sealed_key.py), left out of the score


@dataclass(frozen=True)
class Comparison:
    band: Band
    diff_musd: Optional[float]  # ours - SEC, $ millions
    diff_pct: Optional[float]  # (ours - SEC) / |SEC|: + means ours is too high, - too low
    reason: str = ""


def _is_scale_error(ours: float, sec: float) -> bool:
    ratio = ours / sec
    return abs(ratio / SCALE_FACTOR - 1) <= SCALE_TOLERANCE or abs(ratio * SCALE_FACTOR - 1) <= SCALE_TOLERANCE


def grade(ours: Optional[float], sec: Optional[float]) -> Comparison:
    """The band for our value against the SEC's; the sign and scale checks run before the % bands."""
    if sec is None:
        return Comparison(Band.NO_KEY, None, None, "no SEC fact found")
    if ours is None:
        return Comparison(Band.CRITICAL, None, None, "not extracted")
    diff_musd = ours - sec
    if sec == 0:
        if ours == 0:
            return Comparison(Band.PASS, 0.0, 0.0)
        return Comparison(Band.CRITICAL, diff_musd, None, "SEC value is 0")
    if ours != 0 and (ours > 0) != (sec > 0):
        return Comparison(Band.CRITICAL, diff_musd, None, "wrong sign")
    if ours != 0 and _is_scale_error(ours, sec):
        return Comparison(Band.CRITICAL, diff_musd, None, "x1,000 scale")

    diff_pct = diff_musd / abs(sec) * 100.0
    size = round(abs(diff_pct), 6)  # so an exact 0.5% is not pushed over the line by float noise
    if size <= PASS_PCT:
        band = Band.PASS
    elif size <= MINOR_PCT:
        band = Band.MINOR
    elif size <= MAJOR_PCT:
        band = Band.MAJOR
    else:
        return Comparison(Band.CRITICAL, diff_musd, diff_pct, f"more than {MAJOR_PCT:g}% off")
    return Comparison(band, diff_musd, diff_pct)
