"""The extraction scorecard: every field of every ingested 10-K graded against the SEC answer key, in one grid.

Each filing is graded against the facts filed in that same 10-K (the year as originally reported). Prints a
field x filing grid of bands, the Layer 1 score (PASS % of graded checks; NO KEY left out) with sub-scores per
company, field group and filing, then each FAIL with where its SEC value sits in the stored filing.

Usage (inside the backend container):
    docker exec finance_agent python -m evals.extraction.scorecard [--ticker AMZN] [--refresh-sec]
"""

import argparse
import os
from typing import Dict, List, Tuple

from evals.extraction.compare import Band
from evals.extraction.diagnose import describe
from evals.extraction.filing_check import CheckedField, IngestedFiling, check_filing, ingested_10ks, load_filing
from evals.extraction.printing import WHERE_LEGEND, print_table
from evals.extraction.score import score, scores_by
from evals.extraction.sec_xbrl import us_gaap_facts

CELL = {Band.PASS: "PASS", Band.MINOR: "MINOR", Band.MAJOR: "MAJOR", Band.CRITICAL: "CRIT", Band.NO_KEY: "NOKEY"}


def _column(filing: IngestedFiling) -> str:
    return f"{filing.ticker} {filing.fiscal_year}"


def _print_grid(results: List[Tuple[IngestedFiling, List[CheckedField]]]) -> None:
    header = ["field"] + [_column(filing) for filing, _ in results]
    rows, last_group = [], None
    for i, first in enumerate(results[0][1]):
        if first.group != last_group:
            rows.append([f"[{first.group}]"])
            last_group = first.group
        rows.append([first.field.name] + [CELL[checked[i].result.band] for _, checked in results])
    by_filing = [score(c.result.band for c in checked) for _, checked in results]
    rows.append(["score"] + ["-" if s.pct is None else f"{s.pct:.0f}%" for s in by_filing])
    print_table(header, rows)


def _print_fails(results: List[Tuple[IngestedFiling, List[CheckedField]]]) -> None:
    fails = [(filing, c) for filing, checked in results for c in checked if c.result.band not in (Band.PASS, Band.NO_KEY)]
    print(f"FAILs ({len(fails)}):")
    for filing, c in fails:
        ours = "-" if c.ours is None else f"{c.ours:,.1f}"
        diff = f" {c.result.diff_pct:+.2f}%" if c.result.diff_pct is not None else ""
        reason = f" ({c.result.reason})" if c.result.reason else ""
        heading = f"{_column(filing)} {c.field.name}: ours {ours} vs SEC {c.sec:,.1f}{diff} {c.result.band.value}{reason}"
        print(describe(heading, c.locations) if c.locations else f"  {heading}")
    no_keys = [f"{_column(filing)} {c.field.name}" for filing, checked in results for c in checked if c.result.band is Band.NO_KEY]
    print(f"NO KEY, to find the SEC tag ({len(no_keys)}): {', '.join(no_keys) or 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", help="only this company's filings")
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC files again instead of reading the cache")
    args = parser.parse_args()

    filings = [(t, fy) for t, fy in ingested_10ks() if not args.ticker or t == args.ticker.upper()]
    if not filings:
        raise SystemExit("No ingested 10-K to score.")

    us_gaap_by_ticker: Dict[str, dict] = {}
    results: List[Tuple[IngestedFiling, List[CheckedField]]] = []
    for ticker, fiscal_year in filings:
        if ticker not in us_gaap_by_ticker:
            us_gaap_by_ticker[ticker], downloaded_on = us_gaap_facts(ticker, os.getenv("SEC_USER_AGENT"), refresh=args.refresh_sec)
            print(f"{ticker}: SEC answer key downloaded {downloaded_on.isoformat()}")
        filing = load_filing(ticker, fiscal_year)
        accession, checked = check_filing(filing, us_gaap_by_ticker[ticker])
        print(f"  FY{fiscal_year} (period end {filing.period_end}): graded against original 10-K {accession or 'none found'}")
        results.append((filing, checked))

    print()
    _print_grid(results)
    print()
    cells = [(filing, c) for filing, checked in results for c in checked]
    print(f"Layer 1 extraction score: {score(c.result.band for _, c in cells)}")
    print("By company:")
    for ticker, s in scores_by((filing.ticker, c.result.band) for filing, c in cells).items():
        print(f"  {ticker}: {s}")
    print("By field group:")
    for group, s in scores_by((c.group, c.result.band) for _, c in cells).items():
        print(f"  {group}: {s}")
    print()
    print(WHERE_LEGEND)
    _print_fails(results)


if __name__ == "__main__":
    main()
