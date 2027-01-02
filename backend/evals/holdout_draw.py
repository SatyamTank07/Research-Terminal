"""Draws the holdout: 12 companies nobody has looked at, picked by a fixed seed from a pinned S&P 500 snapshot.

Who is eligible, in order: no Financials or Real Estate (a free-cash-flow DCF does not fit banks, insurers or REITs),
no company already used in any set or check, one ticker per company (share classes share a CIK), and no captive-finance
filer (`CAPTIVE_FINANCE`). The draw takes the sectors alphabetically, shuffles each sector's sorted tickers with one
seeded generator and takes the first with a 10-K on EDGAR, then shuffles the sorted leftover pool with the same
generator and takes the first 3 with a 10-K. A company without a 10-K is the only one ever passed over.

The script prints only tickers and names: never anything read from a filing. Without SEC_USER_AGENT the draw makes no
request and takes every pick as having a 10-K; run it again with one before the filings are downloaded.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.holdout_draw --fetch-snapshot     # once: pins the constituents list
    docker exec research_terminal_backend python -m evals.holdout_draw                      # no request made
    docker exec -e SEC_USER_AGENT="Name email@example.com" research_terminal_backend python -m evals.holdout_draw
"""

import argparse
import json
import os
import random
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Set, Tuple

SEED = 20261222  # the holdout before this one: 20261213
EXCLUDED_SECTORS = {"Financials", "Real Estate"}
# A finance arm funds its customers with debt of its own; whether that debt belongs in total debt is an open
# definition question, so these filers would blur the holdout's score until it is settled.
CAPTIVE_FINANCE: Dict[str, str] = {
    "F": "Ford Credit funds vehicle loans and leases with its own debt",
    "GM": "GM Financial funds vehicle loans and leases with its own debt",
    "PCAR": "PACCAR Financial Services funds truck loans and leases with its own debt",
}
SEEN_BEFORE = {"CRM"}  # once in the eval set and read while fixing ingestion; in no set today
SECTOR_PICKS = 1
EXTRA_PICKS = 3
SNAPSHOT_DATE = "2026-12-13"
SNAPSHOT_PATH = Path(__file__).resolve().parent / f"sp500_snapshot_{SNAPSHOT_DATE}.json"
SNAPSHOT_SOURCE = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


@dataclass(frozen=True)
class Listed:
    ticker: str
    name: str
    sector: str
    cik: int


@dataclass(frozen=True)
class Drawn:
    listed: Listed
    slot: str  # the sector it was drawn for, or "extra"
    skipped: Tuple[str, ...] = ()  # tickers passed over before it for having no 10-K


def load_snapshot(path: Path = SNAPSHOT_PATH) -> List[Listed]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Listed(c["ticker"], c["name"], c["sector"], int(c["cik"])) for c in data["companies"]]


def eligible(companies: Iterable[Listed], used_tickers: Set[str]) -> List[Listed]:
    """The companies the draw may pick, in the given order (see the module docstring for the filters)."""
    companies = [c for c in companies if c.sector not in EXCLUDED_SECTORS]
    used_ciks = {c.cik for c in companies if c.ticker in used_tickers}
    companies = [c for c in companies if c.ticker not in used_tickers and c.cik not in used_ciks]
    first_by_cik: Dict[int, Listed] = {}
    for company in sorted(companies, key=lambda c: c.ticker):
        first_by_cik.setdefault(company.cik, company)
    kept = set(first_by_cik.values())
    return [c for c in companies if c in kept and c.ticker not in CAPTIVE_FINANCE]


def used_tickers() -> Set[str]:
    """Every company of any set or check but the current holdout, which is this draw's result: an opened holdout moves to
    the dev set before the next one is drawn."""
    from evals.ingest_eval_set import DEV_SET, EVAL_SET, NO_DEBT_LINE_CHECK, NO_OPERATING_LINE_CHECK

    return {*EVAL_SET, *DEV_SET, *NO_OPERATING_LINE_CHECK, *NO_DEBT_LINE_CHECK, *SEEN_BEFORE}


def _first_with_10k(candidates: Sequence[Listed], has_10k: Callable[[str], bool], taken: Set[str]) -> Tuple[Listed, Tuple[str, ...]]:
    skipped: List[str] = []
    for company in candidates:
        if company.ticker in taken:
            continue
        if has_10k(company.ticker):
            return company, tuple(skipped)
        skipped.append(company.ticker)
        taken.add(company.ticker)  # never drawn later as an extra either
    raise ValueError("no candidate has a 10-K on EDGAR")


def draw(companies: Sequence[Listed], seed: int, has_10k: Callable[[str], bool]) -> List[Drawn]:
    """One company per sector (alphabetically), then `EXTRA_PICKS` from the leftover pool; the same seed, the same draw."""
    rng = random.Random(seed)
    by_ticker = {c.ticker: c for c in companies}
    taken: Set[str] = set()
    picks: List[Drawn] = []
    for sector in sorted({c.sector for c in companies}):
        tickers = sorted(c.ticker for c in companies if c.sector == sector)
        rng.shuffle(tickers)
        try:
            company, skipped = _first_with_10k([by_ticker[t] for t in tickers], has_10k, taken)
        except ValueError:
            raise ValueError(f"{sector}: no company in the sector has a 10-K on EDGAR") from None
        taken.add(company.ticker)
        picks.append(Drawn(company, sector, skipped))
    pool = sorted(c.ticker for c in companies if c.ticker not in taken)
    rng.shuffle(pool)
    for _ in range(EXTRA_PICKS):
        try:
            company, skipped = _first_with_10k([by_ticker[t] for t in pool], has_10k, taken)
        except ValueError:
            raise ValueError(f"the leftover pool has fewer than {EXTRA_PICKS} companies with a 10-K") from None
        taken.add(company.ticker)
        picks.append(Drawn(company, "extra", skipped))
    return picks


def fetch_snapshot(path: Path = SNAPSHOT_PATH) -> int:
    """Downloads the S&P 500 constituents table and pins it as JSON; returns the number of companies written."""
    import requests
    from bs4 import BeautifulSoup

    response = requests.get(SNAPSHOT_SOURCE, headers={"User-Agent": "finance_agent holdout draw"}, timeout=60)
    response.raise_for_status()
    table = BeautifulSoup(response.text, "html.parser").find("table", id="constituents")
    if table is None:
        raise SystemExit(f"No constituents table found at {SNAPSHOT_SOURCE}.")
    rows = table.find_all("tr")
    # A header may break its words over lines ("GICS<br>Sector"): join them with a space.
    header = [" ".join(cell.get_text(" ", strip=True).split()) for cell in rows[0].find_all(["th", "td"])]
    column = {name: header.index(name) for name in ("Symbol", "Security", "GICS Sector", "CIK")}
    companies = []
    for row in rows[1:]:
        cells = [cell.get_text(strip=True) for cell in row.find_all(["th", "td"])]
        if len(cells) < len(header):
            continue
        companies.append({
            # EDGAR writes share classes with a dash (BRK-B), the index with a dot (BRK.B).
            "ticker": cells[column["Symbol"]].replace(".", "-"),
            "name": cells[column["Security"]],
            "sector": cells[column["GICS Sector"]],
            "cik": int(cells[column["CIK"]]),
        })
    path.write_text(json.dumps({"source": SNAPSHOT_SOURCE, "fetched_on": date.today().isoformat(), "companies": companies},
                               indent=1) + "\n", encoding="utf-8")
    return len(companies)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch-snapshot", action="store_true", help="download the constituents list and pin it")
    args = parser.parse_args()
    if args.fetch_snapshot:
        print(f"Wrote {fetch_snapshot()} companies to {SNAPSHOT_PATH.name}.")
        return 0

    from evals.ingest_eval_set import latest_10ks

    user_agent = os.environ.get("SEC_USER_AGENT")
    if not user_agent:
        print("SEC_USER_AGENT is not set: no pick is checked for a 10-K.")
    companies = eligible(load_snapshot(), used_tickers())
    picks = draw(companies, SEED, lambda ticker: not user_agent or bool(latest_10ks(ticker, user_agent, 1)))
    print(f"Holdout drawn with seed {SEED} from {SNAPSHOT_PATH.name} ({len(companies)} eligible):")
    for pick in picks:
        skipped = f" (passed over, no 10-K: {', '.join(pick.skipped)})" if pick.skipped else ""
        print(f"  {pick.slot}: {pick.listed.ticker} {pick.listed.name}{skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
