"""The ingestion scorecard: every stored 10-K checked against the SEC before any number is read from it.

Step 15 checks that each stored filing is the SEC 10-K it claims to be, with the right period end and fiscal year.
Step 16 checks that each key item (1, 1A, 3, 7, 7A, 8) is stored, complete and under its own label, against the
same item read from the original HTML (downloaded into data/sec_filings/ when not saved yet).
Step 17 checks that each primary statement (income statement, balance sheet, cash flow), found in the same HTML by its
XBRL concepts, is stored as a table and that the Auditor's table search returns it.
Step 18 checks every XBRL-tagged table of the same HTML against its stored chunk: each number stored with its sign, in
its row and column, and each row with all its text cells; every wrong number is listed with its reason.
Prints one row per filing, the Layer 0 score (filings whose every verified check passed) with a pass rate per check,
every failed check and every unverified one (no answer key: neither pass nor fail, left out of the scores).

Usage (inside the backend container; SEC_USER_AGENT is needed only to download the SEC index or a filing):
    docker exec finance_agent python -m evals.ingestion.scorecard [--ticker AMZN] [--refresh-sec]
"""

import argparse
import os
from typing import Dict, List, Tuple

from evals.extraction.printing import print_table
from evals.extraction.sec_xbrl import cik
from evals.ingestion.check import CheckResult, clean_filings, failures, pass_rate_by_check, unverified
from evals.ingestion.filing_dates import check_filing_dates
from evals.ingestion.filing_html import filing_html
from evals.ingestion.html_sections import read_sections
from evals.ingestion.html_statements import STATEMENTS, read_statements
from evals.ingestion.html_tables import read_tables
from evals.ingestion.sec_index import IndexedFiling, annual_report_index
from evals.ingestion.sections import REQUIRED_ITEMS, check_sections
from evals.ingestion.statements import CHECK_PREFIX, check_statements, picked_chunks
from evals.ingestion.stored import StoredFiling, stored_10ks, stored_tables, stored_text_by_label
from evals.ingestion.table_values import CHECKS as TABLE_CHECKS, WrongNumber, check_table_values

LEGEND = (
    "items: N% = share of the HTML item's words stored under its label (PASS >= 95%; over 100% = a neighbour stored\n"
    "  there too); PART = below 95%, text lost; REF = pointer to a Note / Item / MD&A / statements; UNPLACED = points\n"
    "  outside the numbered items; MISSING = nothing stored; NOT FOUND = no heading in the HTML, nothing stored;\n"
    "  UNVERIFIED = stored, no HTML heading to compare (neither pass nor fail, left out of the scores).\n"
    "statements: <st>_stored N% = share of the statement's numbers in one stored table chunk (PASS >= 95%); SPLIT N% =\n"
    "  over neighbouring chunks; PART = numbers lost. <st>_findable: FOUND = the table search returns it; 1 PIECE =\n"
    "  one chunk of a split statement; WRONG N% = another table (N% = statement numbers in it); NONE = nothing returned;\n"
    "  UNVERIFIED = no statement found in the HTML to compare (neither pass nor fail, left out of the scores).\n"
    "tables (every XBRL-tagged HTML table vs its stored chunk, PASS >= 99%): table_values = numbers stored with their\n"
    "  sign; table_cells = numbers in their row (found by its first label) and column; table_labels = rows keeping all\n"
    "  their text cells. Wrong numbers: NOT STORED, VALUE, ROUNDED, SIGN, CAPTION (number in a label lost), ROW LOST,\n"
    "  WRONG CELL, TEXT LOST."
)


def _check(
    filing: StoredFiling, index: List[IndexedFiling], company_cik: int, user_agent
) -> Tuple[List[CheckResult], List[WrongNumber]]:
    sec, checks = check_filing_dates(filing, index)
    html = filing_html(filing, sec, company_cik, user_agent)
    wrong: List[WrongNumber] = []
    if html is None:
        names = [f"item_{item.lower()}" for item in REQUIRED_ITEMS]
        names += [f"{CHECK_PREFIX[st]}_{kind}" for st in STATEMENTS for kind in ("stored", "findable")]
        names += list(TABLE_CHECKS)
        checks += [CheckResult(name, False, "no original HTML saved or findable", "NO HTML") for name in names]
    else:
        tables = stored_tables(filing)
        checks += check_sections(read_sections(html), stored_text_by_label(filing))
        checks += check_statements(read_statements(html), tables, picked_chunks(filing.ticker, filing.fiscal_year))
        table_checks, wrong = check_table_values(read_tables(html), tables)
        checks += table_checks
    print(f"  FY{filing.fiscal_year}: {sec.accession + ' filed ' + sec.filed if sec else 'not in the SEC index'}", flush=True)
    return checks, wrong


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
    wrong_numbers: List[Tuple[StoredFiling, List[WrongNumber]]] = []
    for filing in filings:
        if filing.ticker not in indexes:
            indexes[filing.ticker], downloaded_on = annual_report_index(filing.ticker, user_agent, refresh=args.refresh_sec)
            print(f"{filing.ticker}: SEC filing index downloaded {downloaded_on.isoformat()}", flush=True)
        checks, wrong = _check(filing, indexes[filing.ticker], cik(filing.ticker, user_agent, False), user_agent)
        results.append((filing, checks))
        wrong_numbers.append((filing, wrong))

    print()
    header = ["filing"] + [r.check for r in results[0][1]]
    print_table(header, [[filing.label] + [r.shown for r in checks] for filing, checks in results])
    print(LEGEND)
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
    unknown = unverified((filing.label, checks) for filing, checks in results)
    if unknown:
        print(f"UNVERIFIED ({len(unknown)}):")
        for line in unknown:
            print(f"  {line}")
    listed = [(filing, w) for filing, wrong in wrong_numbers for w in wrong]
    if listed:
        print(f"WRONG TABLE NUMBERS ({len(listed)} rows):")
        for filing, w in listed:
            values = ", ".join(f"{v:,g}" for v in w.values)
            print(f"  {filing.label} {w.table} / {w.row}: {w.reason}" + (f" ({values})" if values else ""))


if __name__ == "__main__":
    main()
