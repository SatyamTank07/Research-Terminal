"""The ingestion scorecard: every stored 10-K checked against the SEC before any number is read from it.

Step 15 checks that each stored filing is the SEC 10-K it claims to be, with the right period end and fiscal year.
Step 16 checks that each key item (1, 1A, 3, 7, 7A, 8) is stored, complete and under its own label, against the
same item read from the original HTML (downloaded into data/sec_filings/ when not saved yet).
Prints one row per filing, the Layer 0 score (filings whose every check passed) with a pass rate per check, and
every failed check.

Usage (inside the backend container; SEC_USER_AGENT is needed only to download the SEC index or a filing):
    docker exec finance_agent python -m evals.ingestion.scorecard [--ticker AMZN] [--refresh-sec]
"""

import argparse
import os
from typing import Dict, List, Tuple

from evals.extraction.printing import print_table
from evals.extraction.sec_xbrl import cik
from evals.ingestion.check import CheckResult, clean_filings, failures, pass_rate_by_check
from evals.ingestion.filing_dates import check_filing_dates
from evals.ingestion.filing_html import filing_html
from evals.ingestion.html_sections import read_sections
from evals.ingestion.sec_index import IndexedFiling, annual_report_index
from evals.ingestion.sections import REQUIRED_ITEMS, check_sections
from evals.ingestion.stored import StoredFiling, stored_10ks, stored_text_by_label

SECTIONS_LEGEND = (
    "items: N% = share of the HTML item's words stored under its label (PASS >= 95%; over 100% = a neighbour stored\n"
    "  there too); PART = below 95%, text lost; REF = pointer to a Note / Item / MD&A / statements; UNPLACED = points\n"
    "  outside the numbered items; MISSING = nothing stored; NOT FOUND = no heading in the HTML, nothing stored;\n"
    "  UNVERIFIED = stored, no HTML heading to compare."
)


def _check(filing: StoredFiling, index: List[IndexedFiling], company_cik: int, user_agent) -> List[CheckResult]:
    sec, checks = check_filing_dates(filing, index)
    html = filing_html(filing, sec, company_cik, user_agent)
    if html is None:
        checks += [CheckResult(f"item_{item.lower()}", False, "no original HTML saved or findable", "NO HTML") for item in REQUIRED_ITEMS]
    else:
        checks += check_sections(read_sections(html), stored_text_by_label(filing))
    print(f"  FY{filing.fiscal_year}: {sec.accession + ' filed ' + sec.filed if sec else 'not in the SEC index'}", flush=True)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", help="only this company's filings")
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC index again instead of reading the cache")
    args = parser.parse_args()

    filings = stored_10ks(args.ticker)
    if not filings:
        raise SystemExit("No stored 10-K to check.")

    user_agent = os.getenv("SEC_USER_AGENT")
    indexes: Dict[str, List[IndexedFiling]] = {}
    results: List[Tuple[StoredFiling, List[CheckResult]]] = []
    for filing in filings:
        if filing.ticker not in indexes:
            indexes[filing.ticker], downloaded_on = annual_report_index(filing.ticker, user_agent, refresh=args.refresh_sec)
            print(f"{filing.ticker}: SEC filing index downloaded {downloaded_on.isoformat()}", flush=True)
        results.append((filing, _check(filing, indexes[filing.ticker], cik(filing.ticker, user_agent, False), user_agent)))

    print()
    header = ["filing"] + [r.check for r in results[0][1]]
    print_table(header, [[filing.label] + [r.shown for r in checks] for filing, checks in results])
    print(SECTIONS_LEGEND)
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
