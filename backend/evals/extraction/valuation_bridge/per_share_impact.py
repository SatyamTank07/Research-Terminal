"""How much one bridge-field error moves our fair value per share; + means our fair value is too high.

fair value per share = (enterprise value - debt + cash + securities - NCI) / the larger of the two share counts.
A dollar error moves equity value 1:1 and is spread over the true share count; a share-count error moves
fair value in proportion, and only when it changes which count (or how large a count) the valuation uses.
"""

from dataclasses import dataclass
from typing import Dict, Optional

# The sign with which each balance enters equity value.
EQUITY_DIRECTION = {
    "total_debt": -1,
    "cash_and_equivalents": +1,
    "marketable_securities": +1,
    "noncontrolling_interests": -1,
}
SHARE_COUNT_FIELDS = ("weighted_diluted_shares", "period_end_shares_outstanding")


@dataclass(frozen=True)
class Impact:
    """Set for a dollar field (`usd_per_share`) or a share-count field (`pct_of_fair_value`)."""

    usd_per_share: Optional[float] = None
    pct_of_fair_value: Optional[float] = None


def valuation_share_count(counts: Dict[str, Optional[float]]) -> Optional[float]:
    """The divisor the valuation uses: the larger of the two share counts, either one when the other is missing."""
    present = [counts.get(name) for name in SHARE_COUNT_FIELDS if counts.get(name)]
    return max(present) if present else None


def per_share_impact(
    name: str, ours: Optional[float], sec: Optional[float],
    ours_by_name: Dict[str, Optional[float]], sec_by_name: Dict[str, Optional[float]],
) -> Optional[Impact]:
    """The impact of our value for field `name` against the SEC's, all other inputs taken as the SEC files them.

    None for a field outside the bridge, for a field the SEC has no answer for, and for a dollar error
    with no share count on either side.
    """
    if sec is None:
        return None
    if name in EQUITY_DIRECTION:
        if ours is None:
            return None
        shares = valuation_share_count(sec_by_name) or valuation_share_count(ours_by_name)
        if not shares:
            return None
        return Impact(usd_per_share=EQUITY_DIRECTION[name] * (ours - sec) / shares)
    if name in SHARE_COUNT_FIELDS:
        true_divisor = valuation_share_count(sec_by_name)
        ours_divisor = valuation_share_count({**sec_by_name, name: ours})
        if not true_divisor or not ours_divisor:
            return None
        return Impact(pct_of_fair_value=(true_divisor / ours_divisor - 1) * 100.0)
    return None
