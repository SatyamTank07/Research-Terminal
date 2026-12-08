"""The extraction scorecard: every field of every ingested 10-K graded against the SEC answer key, in one grid.

Each filing is graded against the facts filed in that same 10-K (the year as originally reported). Prints a
field x filing grid of bands, the Layer 1 score (PASS % of graded checks; NO KEY left out) with sub-scores per
company, field group and filing, each FAIL with where its SEC value sits in the stored filing, then what changed
against the saved baseline (`evals/baselines/extraction.json`).

The holdout is never printed in detail: a `--holdout` run (or a `--ticker` naming a holdout company) shows only the
aggregate scores, unless `--show-holdout-details` is passed, which makes the holdout no longer clean.

Usage (inside the backend container):
    docker exec finance_agent python -m evals.extraction.scorecard [--ticker AMZN | --dev | --holdout] [--refresh-sec] [--save-baseline] [--show-holdout-details]
"""

import argparse
import os
from datetime import date
from typing import Dict, List, Optional, Tuple

from evals.extraction import baseline
from evals.filing_cik import company_cik
from evals.ingestion.sample import run_scope, scope_tickers
from evals.extraction.baseline import Baseline, Case, Change, Diff
from evals.extraction.compare import Band
from evals.extraction.diagnose import describe
from evals.extraction.filing_check import CheckedField, IngestedFiling, check_filing, ingested_10ks, load_filing
from evals.extraction.printing import WHERE_LEGEND, print_table
from evals.extraction.score import score, scores_by
from evals.extraction.sec_xbrl import us_gaap_facts

CELL = {Band.PASS: "PASS", Band.MINOR: "MINOR", Band.MAJOR: "MAJOR", Band.CRITICAL: "CRIT", Band.NO_KEY: "NOKEY", Band.ACCEPTED: "ACCPT"}
HOLDOUT_HIDDEN = "Holdout details hidden: only the aggregate scores are shown (--show-holdout-details prints them)."
HOLDOUT_UNCLEAN = "WARNING: the holdout is no longer clean after this run: its details are printed."


def _covers_holdout(scope: str, ticker: Optional[str]) -> bool:
    """True when the run covers a holdout company: a `--holdout` run, or a `--ticker` that names one."""
    return scope == "holdout" or (ticker is not None and ticker.upper() in scope_tickers("holdout"))


def hides_details(scope: str, ticker: Optional[str], show_holdout_details: bool) -> bool:
    """A run that covers the holdout prints aggregate scores only, unless `--show-holdout-details` asks for details."""
    return _covers_holdout(scope, ticker) and not show_holdout_details


def holdout_ticker_error(ticker: Optional[str], show_holdout_details: bool) -> Optional[str]:
    """Why a `--ticker` naming a holdout company is refused, or None when the run may go ahead."""
    if ticker and ticker.upper() in scope_tickers("holdout") and not show_holdout_details:
        return (f"{ticker.upper()} is a holdout company: its details stay hidden. Pass --show-holdout-details to print "
                "them (the holdout is no longer clean after that run).")
    return None


def holdout_warning(scope: str, ticker: Optional[str], show_holdout_details: bool) -> Optional[str]:
    """The warning a run prints when it shows holdout details."""
    return HOLDOUT_UNCLEAN if show_holdout_details and _covers_holdout(scope, ticker) else None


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
    fails = [(filing, c) for filing, checked in results for c in checked
             if c.result.band not in (Band.PASS, Band.NO_KEY, Band.ACCEPTED)]
    print(f"FAILs ({len(fails)}):")
    for filing, c in fails:
        ours = "-" if c.ours is None else f"{c.ours:,.1f}"
        diff = f" {c.result.diff_pct:+.2f}%" if c.result.diff_pct is not None else ""
        reason = f" ({c.result.reason})" if c.result.reason else ""
        heading = f"{_column(filing)} {c.field.name}: ours {ours} vs SEC {c.sec:,.1f}{diff} {c.result.band.value}{reason}"
        print(describe(heading, c.locations) if c.locations else f"  {heading}")
    no_keys = [f"{_column(filing)} {c.field.name}" for filing, checked in results for c in checked if c.result.band is Band.NO_KEY]
    print(f"NO KEY, to find the SEC tag ({len(no_keys)}): {', '.join(no_keys) or 'none'}")
    accepted = [(filing, c) for filing, checked in results for c in checked if c.result.band is Band.ACCEPTED]
    print(f"ACCEPTED definition differences, left out of the score ({len(accepted)}):")
    for filing, c in accepted:
        diff = f" {c.result.diff_pct:+.2f}%" if c.result.diff_pct is not None else ""
        print(f"  {_column(filing)} {c.field.name}: ours {_value(c.ours)} vs SEC {_value(c.sec)}{diff}: {c.result.reason}")


def _cases(results: List[Tuple[IngestedFiling, List[CheckedField]]]) -> List[Case]:
    return [
        Case(filing.ticker, filing.fiscal_year, c.group, c.field.name, c.ours, c.sec, c.result.band, c.result.diff_pct)
        for filing, checked in results
        for c in checked
    ]


def _value(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:,.1f}"


def _change_line(change: Change) -> str:
    before, after = change.before, change.after
    values = f"ours {_value(before.ours)} -> {_value(after.ours)}, SEC {_value(before.sec)}"
    if after.sec != before.sec:
        values += f" -> {_value(after.sec)}"
    return f"  {after.label()}: {before.band.value} -> {after.band.value} ({values})"


def _print_diff(saved: Baseline, changes: Diff) -> None:
    before, after = changes.before, changes.after
    delta = "" if before.pct is None or after.pct is None else f" ({after.pct - before.pct:+.1f} pp)"
    print(f"vs baseline of {saved.run_on}: {before} -> {after}{delta}")
    for title, items in (
        ("REGRESSED (PASS -> FAIL or ACCEPTED, ACCEPTED -> FAIL)", changes.regressed),
        ("FIXED (FAIL -> PASS)", changes.fixed),
        ("WORSE (FAIL band up)", changes.worse),
        ("BETTER (FAIL band down)", changes.better),
        ("ANSWER KEY CHANGED (to or from NO KEY, newly ACCEPTED, or ACCEPTED -> PASS)", changes.key_changed),
    ):
        print(f"{title} ({len(items)}):")
        for change in items:
            print(_change_line(change))
    for title, cases in (("NEW CASES", changes.added), ("CASES GONE", changes.removed)):
        if cases:
            print(f"{title} ({len(cases)}): {', '.join(case.label() for case in cases)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", help="only this company's filings")
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC files again instead of reading the cache")
    parser.add_argument("--save-baseline", action="store_true", help="save this run as the baseline later runs compare with")
    parser.add_argument("--dev", action="store_true", help="only the dev-set companies (never part of a baseline)")
    parser.add_argument("--holdout", action="store_true", help="only the holdout companies (never part of a baseline)")
    parser.add_argument("--show-holdout-details", action="store_true", help="also print the holdout's details (the holdout is then no longer clean)")
    args = parser.parse_args()
    scope = run_scope(args.dev, args.holdout)
    if args.save_baseline and (args.ticker or scope != "eval"):
        raise SystemExit("--save-baseline needs the full run: a --ticker, --dev or --holdout run would change the filings in it.")
    error = holdout_ticker_error(args.ticker, args.show_holdout_details)
    if error:
        parser.error(error)
    hidden = hides_details(scope, args.ticker, args.show_holdout_details)
    warning = holdout_warning(scope, args.ticker, args.show_holdout_details)

    tickers = {args.ticker.upper()} if args.ticker else scope_tickers(scope)
    filings = [(t, fy) for t, fy in ingested_10ks() if t in tickers]
    if not filings:
        raise SystemExit("No ingested 10-K to score.")

    us_gaap_by_ticker: Dict[str, dict] = {}
    downloaded: Dict[str, str] = {}
    accessions: Dict[str, Optional[str]] = {}
    results: List[Tuple[IngestedFiling, List[CheckedField]]] = []
    for ticker, fiscal_year in filings:
        if ticker not in us_gaap_by_ticker:
            user_agent = os.getenv("SEC_USER_AGENT")
            us_gaap_by_ticker[ticker], downloaded_on = us_gaap_facts(
                ticker, user_agent, refresh=args.refresh_sec, company_cik=company_cik(ticker, user_agent, False)
            )
            downloaded[ticker] = downloaded_on.isoformat()
            print(f"{ticker}: SEC answer key downloaded {downloaded[ticker]}")
        filing = load_filing(ticker, fiscal_year)
        accession, checked = check_filing(filing, us_gaap_by_ticker[ticker])
        accessions[_column(filing)] = accession
        print(f"  FY{fiscal_year} (period end {filing.period_end}): graded against original 10-K {accession or 'none found'}")
        results.append((filing, checked))

    if warning:
        print(warning)
    print()
    if not hidden:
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
    if hidden:
        print(HOLDOUT_HIDDEN)
    else:
        print(WHERE_LEGEND)
        _print_fails(results)

    cases = _cases(results)
    # A holdout run is not diffed: the baseline holds no holdout filing, so the diff would compare against nothing.
    if not hidden:
        print()
        saved = baseline.load()
        if saved is None:
            print(f"No baseline saved yet at {baseline.BASELINE_PATH}.")
        else:
            _print_diff(saved, baseline.diff(saved, cases))
    if args.save_baseline:
        baseline.save(Baseline(date.today().isoformat(), downloaded, accessions, tuple(cases)))
        print(f"Saved this run as the baseline: {baseline.BASELINE_PATH}")


if __name__ == "__main__":
    main()
