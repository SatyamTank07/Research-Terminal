"""Draws unseen companies whose latest 10-K tags no debt at its year-end, to check the "no debt anywhere means 0" rule
on filers nobody has looked at.

Eligible as for the holdout draw (`holdout_draw.eligible`): the pinned S&P 500 snapshot less Financials, Real Estate,
captive-finance filers and every company already used (eval, dev, holdout, `NO_OPERATING_LINE_CHECK` and, for a later
draw, `NO_DEBT_LINE_CHECK`). The eligible tickers, sorted, are shuffled with `SEED`; walking that order, a company is
picked when the SEC's companyfacts hold no non-zero us-gaap debt balance (the tagged reader's debt families) dated the
latest 10-K's year-end. Nothing else is read from a filing, and only tickers and names are printed.

Usage (inside the backend container; SEC_USER_AGENT is needed for companyfacts):
    docker exec research_terminal_backend python -m evals.no_debt_line_draw [--picks 10]
"""

import argparse
import os
from typing import Optional

from app.agents.specialized.financial_auditor.context.tagged.fields import DEBT, DEBT_BALANCES
from evals.extraction.sec_xbrl import us_gaap_facts
from evals.holdout_draw import eligible, load_snapshot
from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT, NO_DEBT_LINE_CHECK, NO_OPERATING_LINE_CHECK
from evals.no_operating_line_draw import YEAR_CONCEPTS, _latest_10k_year, draw

SEED = 20261221
PICKS = 10


def _year_end(us_gaap: dict, year: int) -> Optional[str]:
    """The fiscal year-end of the company's 10-K for `year`: where its year of net income ends (the balance-sheet
    date). A balance dated later (a subsequent event, a cover-page count) is not the year-end."""
    ends = [entry["end"] for concept in YEAR_CONCEPTS for unit in us_gaap.get(concept, {}).get("units", {}).values()
            for entry in unit if entry.get("form") == "10-K" and entry.get("fy") == year and entry.get("start")
            and entry.get("end")]
    return max(ends) if ends else None


def tags_no_debt(us_gaap: dict) -> bool:
    """The latest 10-K carries no non-zero debt balance dated its year-end (a company may still tag one under its
    own taxonomy; the filing itself decides when it is scored)."""
    year = _latest_10k_year(us_gaap)
    end = _year_end(us_gaap, year) if year is not None else None
    if end is None:
        return False
    for concept in DEBT + DEBT_BALANCES:
        for unit in us_gaap.get(concept, {}).get("units", {}).values():
            if any(entry.get("form") == "10-K" and entry.get("fy") == year and entry.get("end") == end
                   and "start" not in entry and entry.get("val") for entry in unit):
                return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--picks", type=int, default=PICKS)
    args = parser.parse_args()
    user_agent = os.environ.get("SEC_USER_AGENT")
    if not user_agent:
        print("SEC_USER_AGENT is not set.")
        return 2
    used = (set(EVAL_SET) | set(DEV_SET) | set(HOLDOUT) | set(NO_OPERATING_LINE_CHECK)
            | set(NO_DEBT_LINE_CHECK))
    companies = eligible(load_snapshot(), used)

    def qualifies(ticker: str) -> bool:
        try:
            return tags_no_debt(us_gaap_facts(ticker, user_agent)[0])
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
