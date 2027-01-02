"""The ingestion scorecard: every stored 10-K checked against the SEC before any number is read from it.

Step 15 checks that each stored filing is the SEC 10-K it claims to be, with the right period end and fiscal year.
Step 16 checks that each key item (1, 1A, 3, 7, 7A, 8) is stored, complete and under its own label, against the
same item read from the original HTML (downloaded into data/sec_filings/ when not saved yet).
Step 17 checks that each primary statement (income statement, balance sheet, cash flow), found in the same HTML by its
XBRL concepts, is stored as a table and that the Auditor's table search returns it.
Step 18 checks every XBRL-tagged table of the same HTML against its stored chunk: each number stored with its sign, in
its row and column, and each row with all its text cells; every wrong number is listed with its reason.
Prints one row per filing, the Layer 0 score (filings whose every verified check passed) with a pass rate per check,
every failed check and every unverified one (no answer key: neither pass nor fail, left out of the scores), then what
changed against the saved baseline (`evals/baselines/ingestion.json`).

Usage (inside the backend container; SEC_USER_AGENT is needed only to download the SEC index or a filing):
    docker exec research_terminal_backend python -m evals.ingestion.scorecard [--ticker AMZN | --sample | --dev | --holdout] [--refresh-sec] [--save-baseline] [--show-holdout-details]

A run that covers the holdout prints only the aggregate scores (no per-filing row, failure or wrong number) and is never
compared with the baseline, unless --show-holdout-details asks for its details, after which the holdout is no longer clean.
"""

import argparse
import os
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional

from evals.extraction.printing import print_table
from evals.filing_cik import company_cik
from evals.holdout_view import (
    HOLDOUT_HIDDEN, hides_details, holdout_ticker_error, holdout_warning, missing_holdout_notice, quiet_logs,
)
from evals.ingestion import baseline
from evals.ingestion.baseline import Baseline, Case, Diff, Wrong
from evals.ingestion.check import CheckResult, clean_filings, failures, pass_rate_by_check, unverified
from evals.ingestion.filing_dates import check_filing_dates
from evals.ingestion.filing_html import filing_html
from evals.ingestion.html_answer_key import read_answer_key
from evals.ingestion.html_statements import STATEMENTS
from evals.ingestion.sample import in_sample, in_scope, run_scope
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


@dataclass(frozen=True)
class FilingRun:
    filing: StoredFiling
    checks: List[CheckResult]
    wrong: List[Wrong]
    accession: Optional[str]  # of the SEC 10-K it was matched to
    html: Optional[str]  # file name of the original HTML graded against


def _check(filing: StoredFiling, index: List[IndexedFiling], company_cik: int, user_agent) -> FilingRun:
    sec, checks = check_filing_dates(filing, index)
    html = filing_html(filing, sec, company_cik, user_agent)
    wrong: List[WrongNumber] = []
    if html is None:
        names = [f"item_{item.lower()}" for item in REQUIRED_ITEMS]
        names += [f"{CHECK_PREFIX[st]}_{kind}" for st in STATEMENTS for kind in ("stored", "findable")]
        names += list(TABLE_CHECKS)
        checks += [CheckResult(name, False, "no original HTML saved or findable", baseline.NO_HTML) for name in names]
    else:
        key = read_answer_key(html)
        tables = stored_tables(filing)
        checks += check_sections(key.sections, stored_text_by_label(filing))
        checks += check_statements(key.statements, tables, picked_chunks(filing.ticker, filing.fiscal_year))
        table_checks, wrong = check_table_values(key.tables, tables)
        checks += table_checks
    print(f"  FY{filing.fiscal_year}: {sec.accession + ' filed ' + sec.filed if sec else 'not in the SEC index'}", flush=True)
    rows = [Wrong(filing.ticker, filing.fiscal_year, w.html_table, w.row, w.reason, w.table, w.values) for w in wrong]
    return FilingRun(filing, checks, rows, sec.accession if sec else None, html.name if html else None)


def _print_diff(saved: Baseline, changes: Diff) -> None:
    print(f"vs baseline of {saved.run_on}: {changes.before} -> {changes.after} filings clean")
    for title, items in (
        ("REGRESSED (PASS -> FAIL)", changes.regressed),
        ("FIXED (FAIL -> PASS)", changes.fixed),
        ("WORSE (still FAIL, % down)", changes.worse),
        ("BETTER (still FAIL, % up)", changes.better),
        ("CHANGED (still FAIL, no % to compare)", changes.changed),
        ("ANSWER KEY CHANGED (to or from UNVERIFIED / NO HTML)", changes.key_changed),
    ):
        print(f"{title} ({len(items)}):")
        for change in items:
            print(f"  {change.line()}")
    for title, rows in (("NEW WRONG TABLE NUMBERS", changes.new_wrong), ("WRONG TABLE NUMBERS GONE", changes.gone_wrong)):
        print(f"{title} ({len(rows)} rows):")
        for row in rows:
            print(f"  {row.label()}")
    for title, cases in (("NEW CASES", changes.added), ("CASES GONE", changes.removed)):
        if cases:
            print(f"{title} ({len(cases)}): {', '.join(case.label() for case in cases)}")


def print_report(runs: List[FilingRun], hidden: bool) -> None:
    """The run's report: every filing in detail, or with `hidden` only the aggregate scores."""
    print()
    if not hidden:
        header = ["filing"] + [r.check for r in runs[0].checks]
        print_table(header, [[run.filing.label] + [r.shown for r in run.checks] for run in runs])
        print(LEGEND)
        print()
    checks_only = [run.checks for run in runs]
    print(f"Layer 0 ingestion score: {clean_filings(checks_only)} filings clean")
    print("By check:")
    for name, rate in pass_rate_by_check(checks_only).items():
        print(f"  {name}: {rate}")
    if hidden:
        print(HOLDOUT_HIDDEN)
        return
    failed = failures((run.filing.label, run.checks) for run in runs)
    print(f"FAILs ({len(failed)}):")
    for line in failed:
        print(f"  {line}")
    unknown = unverified((run.filing.label, run.checks) for run in runs)
    if unknown:
        print(f"UNVERIFIED ({len(unknown)}):")
        for line in unknown:
            print(f"  {line}")
    wrong = [row for run in runs for row in run.wrong]
    if wrong:
        print(f"WRONG TABLE NUMBERS ({len(wrong)} rows):")
        for row in wrong:
            print(f"  {row.label()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", help="only this company's filings")
    parser.add_argument("--sample", action="store_true", help="only the ingestion-fix sample (evals.ingestion.sample)")
    parser.add_argument("--dev", action="store_true", help="only the dev-set companies (never part of a baseline)")
    parser.add_argument("--holdout", action="store_true", help="only the holdout companies (never part of a baseline)")
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC index again instead of reading the cache")
    parser.add_argument("--save-baseline", action="store_true", help="save this run as the baseline later runs compare with")
    parser.add_argument("--show-holdout-details", action="store_true", help="also print the holdout's details (the holdout is then no longer clean)")
    args = parser.parse_args()
    scope = run_scope(args.dev, args.holdout)
    if args.save_baseline and (args.ticker or args.sample or scope != "eval"):
        raise SystemExit("--save-baseline needs the full run: a --ticker, --sample, --dev or --holdout run would change the filings in it.")
    error = holdout_ticker_error(args.ticker, args.show_holdout_details)
    if error:
        parser.error(error)
    hidden = hides_details(scope, args.ticker, args.show_holdout_details)
    warning = holdout_warning(scope, args.ticker, args.show_holdout_details)

    filings = stored_10ks(args.ticker)
    if not args.ticker:
        filings = in_scope(filings, scope)
    if args.sample:
        filings = in_sample(filings)
    if not filings:
        raise SystemExit("No stored 10-K to check.")

    user_agent = os.getenv("SEC_USER_AGENT")
    indexes: Dict[str, List[IndexedFiling]] = {}
    downloaded: Dict[str, str] = {}
    ciks: Dict[str, int] = {}
    runs: List[FilingRun] = []
    for filing in filings:
        if filing.ticker not in indexes:
            ciks[filing.ticker] = company_cik(filing.ticker, user_agent, False)
            indexes[filing.ticker], downloaded_on = annual_report_index(
                filing.ticker, user_agent, refresh=args.refresh_sec, company_cik=ciks[filing.ticker]
            )
            downloaded[filing.ticker] = downloaded_on.isoformat()
            print(f"{filing.ticker}: SEC filing index downloaded {downloaded[filing.ticker]}", flush=True)
        with quiet_logs(hidden):
            runs.append(_check(filing, indexes[filing.ticker], ciks[filing.ticker], user_agent))

    if warning:
        print(warning)
    print_report(runs, hidden)
    notice = missing_holdout_notice(scope, {filing.ticker for filing in filings})
    if notice:
        print(notice)

    if hidden:
        return
    print()
    wrong = [row for run in runs for row in run.wrong]
    cases = [Case.of(run.filing.ticker, run.filing.fiscal_year, r) for run in runs for r in run.checks]
    saved = baseline.load()
    if saved is None:
        print(f"No baseline saved yet at {baseline.BASELINE_PATH}.")
    else:
        _print_diff(saved, baseline.diff(saved, cases, wrong))
    if args.save_baseline:
        provenance = {run.filing.label: {"accession": run.accession, "html": run.html} for run in runs}
        baseline.save(Baseline(date.today().isoformat(), downloaded, provenance, tuple(cases), tuple(wrong)))
        print(f"Saved this run as the baseline: {baseline.BASELINE_PATH}")


if __name__ == "__main__":
    main()
