"""The ingestion scorecard: every stored 10-K checked against the SEC before any number is read from it.

Step 15 checks that each stored filing is the SEC 10-K it claims to be, with the right period end and fiscal year.
Prints one row per filing, the Layer 0 score (filings whose every check passed) with a pass rate per check, and
every failed check.

Usage (inside the backend container; SEC_USER_AGENT is needed only to download the SEC index):
    docker exec finance_agent python -m evals.ingestion.scorecard [--ticker AMZN] [--refresh-sec]
"""

import argparse
import os
from typing import Dict, List, Tuple

from evals.extraction.printing import print_table
from evals.ingestion.check import CheckResult, clean_filings, failures, pass_rate_by_check
from evals.ingestion.filing_dates import check_filing_dates
from evals.ingestion.sec_index import IndexedFiling, annual_report_index
from evals.ingestion.stored import StoredFiling, stored_10ks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", help="only this company's filings")
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC index again instead of reading the cache")
    args = parser.parse_args()

    filings = stored_10ks(args.ticker)
    if not filings:
        raise SystemExit("No stored 10-K to check.")

    indexes: Dict[str, List[IndexedFiling]] = {}
    results: List[Tuple[StoredFiling, List[CheckResult]]] = []
    rows = []
    for filing in filings:
        if filing.ticker not in indexes:
            indexes[filing.ticker], downloaded_on = annual_report_index(
                filing.ticker, os.getenv("SEC_USER_AGENT"), refresh=args.refresh_sec
            )
            print(f"{filing.ticker}: SEC filing index downloaded {downloaded_on.isoformat()}")
        sec, checks = check_filing_dates(filing, indexes[filing.ticker])
        results.append((filing, checks))
        rows.append(
            [filing.label, filing.source_filename, filing.period_end or "-", sec.period_end if sec else "-",
             sec.accession if sec else "-", sec.filed if sec else "-"]
            + ["PASS" if r.passed else "FAIL" for r in checks]
        )

    print()
    print_table(["filing", "file", "stored end", "SEC end", "accession", "filed"] + [r.check for r in results[0][1]], rows)
    print()
    checks_only = [checks for _, checks in results]
    print(f"Layer 0 ingestion score: {clean_filings(checks_only)} filings clean")
    print("By check:")
    for name, rate in pass_rate_by_check(checks_only).items():
        print(f"  {name}: {rate}")
    failed = failures((filing.label, checks) for filing, checks in results)
    print(f"FAILs ({len(failed)}):")
    for line in failed:
        print(f"  {line}")


if __name__ == "__main__":
    main()
