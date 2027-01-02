"""Draws unseen companies whose latest 10-K prints no operating income line, to check the operating-income derivation
on filers nobody has looked at.

Eligible as for the holdout draw (`holdout_draw.eligible`): the pinned S&P 500 snapshot less Financials, Real Estate,
captive-finance filers and every eval, dev and holdout company (and, for a later draw, the companies a draw
already gave: `NO_OPERATING_LINE_CHECK`). The eligible tickers, sorted, are shuffled with
`SEED`; walking that order, a company is picked when the SEC's companyfacts for its latest 10-K fiscal year hold no
us-gaap OperatingIncomeLoss fact. Nothing else is read from a filing, and only tickers and names are printed.

Usage (inside the backend container; SEC_USER_AGENT is needed for companyfacts):
    docker exec research_terminal_backend python -m evals.no_operating_line_draw [--picks 5]
"""

import argparse
import os
import random
from typing import Callable, List, Optional, Sequence

from evals.extraction.sec_xbrl import us_gaap_facts
from evals.holdout_draw import Listed, eligible, load_snapshot
from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT, NO_OPERATING_LINE_CHECK

SEED = 20261220
PICKS = 5
YEAR_CONCEPTS = ("NetIncomeLoss", "ProfitLoss")


def _latest_10k_year(us_gaap: dict) -> Optional[int]:
    years = [entry.get("fy") for concept in YEAR_CONCEPTS for unit in us_gaap.get(concept, {}).get("units", {}).values()
             for entry in unit if entry.get("form") == "10-K" and entry.get("fy")]
    return max(years) if years else None


def prints_no_operating_line(us_gaap: dict) -> bool:
    """The latest 10-K fiscal year carries no us-gaap OperatingIncomeLoss fact (a company tag may still print one)."""
    year = _latest_10k_year(us_gaap)
    if year is None:
        return False
    entries = [entry for unit in us_gaap.get("OperatingIncomeLoss", {}).get("units", {}).values() for entry in unit]
    return not any(entry.get("form") == "10-K" and entry.get("fy") == year for entry in entries)


def draw(companies: Sequence[Listed], seed: int, picks: int, qualifies: Callable[[str], bool]) -> List[Listed]:
    order = sorted(c.ticker for c in companies)
    random.Random(seed).shuffle(order)
    by_ticker = {c.ticker: c for c in companies}
    chosen: List[Listed] = []
    for ticker in order:
        if len(chosen) == picks:
            break
        if qualifies(ticker):
            chosen.append(by_ticker[ticker])
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--picks", type=int, default=PICKS)
    args = parser.parse_args()
    user_agent = os.environ.get("SEC_USER_AGENT")
    if not user_agent:
        print("SEC_USER_AGENT is not set.")
        return 2
    used = set(EVAL_SET) | set(DEV_SET) | set(HOLDOUT) | set(NO_OPERATING_LINE_CHECK)
    companies = eligible(load_snapshot(), used)

    def qualifies(ticker: str) -> bool:
        try:
            return prints_no_operating_line(us_gaap_facts(ticker, user_agent)[0])
        except Exception as error:  # a company the SEC has no facts for is passed over
            print(f"  {ticker}: passed over ({type(error).__name__})")
            return False

    chosen = draw(companies, SEED, args.picks, qualifies)
    print(f"Drawn with seed {SEED} from {len(companies)} eligible companies:")
    for company in chosen:
        print(f"  {company.ticker}  {company.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
