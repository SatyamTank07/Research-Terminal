"""The extraction scorecard: every field of every ingested 10-K graded against the reviewed answer key, in one grid.

Eval and dev filings are graded against the frozen key (`answer_key.py`), holdout filings against the sealed key; a
filing with no slice yet is listed and not graded. Prints a field x filing grid of bands, the Layer 1 score (PASS % of
graded checks; NO KEY and UNCLEAR left out) with sub-scores per company, field group and filing, each FAIL with where
its key value sits in the stored filing, then what changed against the saved baseline
(`evals/baselines/extraction.json`). `--key-drift` also lists, per eval or dev filing, where the key and the SEC tag
recipes differ (a report, never scored; SEC_USER_AGENT is needed only when an SEC file is downloaded).

The holdout is never printed in detail: a `--holdout` run (or a `--ticker` naming a holdout company) shows only the
aggregate scores, unless `--show-holdout-details` is passed, which makes the holdout no longer clean.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.extraction.scorecard [--extractor names|tagged [--layers 4|6]] [--ticker AMZN | --dev | --holdout] [--save-baseline] [--show-holdout-details] [--key-drift [--refresh-sec]]

Scores read correct / wrong / gap: a wrong value is false confidence, a gap is honest. `--extractor tagged` grades the
tagged extractor (iXBRL facts) against the same key and keeps its own baseline (`evals/baselines/extraction_tagged.json`);
it also tallies why values were withheld and lists the fields the Auditor reads that the key does not grade.
"""

import argparse
import os
from collections import Counter
from datetime import date
from typing import Dict, List, Optional, Tuple

from evals.extraction import baseline
from evals.filing_cik import company_cik
from evals.ingest_eval_set import HOLDOUT
from evals.holdout_view import (
    HOLDOUT_HIDDEN, hides_details, holdout_ticker_error, holdout_warning, missing_holdout_notice, quiet_logs,
)
from evals.ingestion.sample import run_scope, scope_tickers
from evals.extraction.baseline import Baseline, Case, Change, Diff
from evals.extraction.compare import Band
from evals.extraction.diagnose import describe
from evals.extraction.answer_key import key_cells
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from evals.extraction.filing_check import (CheckedField, IngestedFiling, check_filing, ingested_10ks, load_filing,
                                          our_extraction)
from evals.extraction.key_drift import key_drift
from evals.extraction.key_slice import FilingCells
from evals.extraction.printing import WHERE_LEGEND, print_table
from evals.extraction.score import score, scores_by
from evals.extraction.sealed_key import cells_for, key_for_run
from evals.extraction.sec_xbrl import us_gaap_facts

CELL = {Band.PASS: "PASS", Band.MINOR: "MINOR", Band.MAJOR: "MAJOR", Band.CRITICAL: "CRIT", Band.NO_KEY: "NOKEY",
        Band.UNCLEAR: "UNCLR"}


def _cell(c: CheckedField) -> str:
    return "GAP" if c.result.band is Band.CRITICAL and c.ours is None else CELL[c.result.band]


def _column(filing: IngestedFiling) -> str:
    return f"{filing.ticker} {filing.fiscal_year}"


def _print_grid(results: List[Tuple[IngestedFiling, List[CheckedField]]]) -> None:
    header = ["field"] + [_column(filing) for filing, _ in results]
    rows, last_group = [], None
    for i, first in enumerate(results[0][1]):
        if first.group != last_group:
            rows.append([f"[{first.group}]"])
            last_group = first.group
        rows.append([first.field.name] + [_cell(checked[i]) for _, checked in results])
    by_filing = [score((c.result.band, c.ours) for c in checked) for _, checked in results]
    rows.append(["score"] + ["-" if s.pct is None else f"{s.pct:.0f}%" for s in by_filing])
    print_table(header, rows)


def _print_fails(results: List[Tuple[IngestedFiling, List[CheckedField]]]) -> None:
    fails = [(filing, c) for filing, checked in results for c in checked
             if c.result.band not in (Band.PASS, Band.NO_KEY, Band.UNCLEAR)]
    print(f"FAILs ({len(fails)}):")
    for filing, c in fails:
        ours = "-" if c.ours is None else f"{c.ours:,.1f}"
        diff = f" {c.result.diff_pct:+.2f}%" if c.result.diff_pct is not None else ""
        reason = f" ({c.result.reason})" if c.result.reason else ""
        heading = f"{_column(filing)} {c.field.name}: ours {ours} vs key {c.key:,.1f}{diff} {c.result.band.value}{reason}"
        print(describe(heading, c.locations) if c.locations else f"  {heading}")
    for band, title in ((Band.NO_KEY, "NO KEY, not in the filing"), (Band.UNCLEAR, "UNCLEAR, not settled by the filing")):
        cells = [f"{_column(filing)} {c.field.name}" for filing, checked in results for c in checked if c.result.band is band]
        print(f"{title} ({len(cells)}): {', '.join(cells) or 'none'}")


def print_scores(cells: List[Tuple[IngestedFiling, CheckedField]], hidden: bool) -> None:
    """The overall score, then per field group; per company too unless `hidden` (a company's score points at its filing).
    A hidden run prints the totals per field instead: it has no grid to read them from."""
    print(f"Layer 1 extraction score: {score((c.result.band, c.ours) for _, c in cells)}")
    if not hidden:
        print("By company:")
        for ticker, s in scores_by((filing.ticker, c.result.band, c.ours) for filing, c in cells).items():
            print(f"  {ticker}: {s}")
    print("By field group:")
    for group, s in scores_by((c.group, c.result.band, c.ours) for _, c in cells).items():
        print(f"  {group}: {s}")
    if hidden:
        print("By field (right / wrong / gap):")
        for name, s in scores_by((c.field.name, c.result.band, c.ours) for _, c in cells).items():
            print(f"  {name}: {s.passed} / {s.wrong} / {s.gap}")


def print_gap_reasons(cells: List[Tuple[IngestedFiling, CheckedField]]) -> None:
    """Why the extractor withheld a value the key has (aggregate counts only)."""
    gaps = Counter(c.status or "no status" for _, c in cells
                   if c.ours is None and c.result.band not in (Band.NO_KEY, Band.UNCLEAR))
    print(f"Gap reasons ({sum(gaps.values())}): " + (", ".join(f"{k} {n}" for k, n in gaps.most_common()) or "none"))


def review_tallies(results: List[Tuple[IngestedFiling, List[CheckedField]]], layers: int) -> Counter:
    """Layers 5-6 over the graded cells (aggregate counts only): flagged, what the decision did, whether a switch
    matches the key, and the picks the confidence call never reached."""
    tallies: Counter = Counter()
    for filing, checked in results:
        provenance = our_extraction(filing.ticker, filing.fiscal_year, "tagged", layers).field_provenance
        for c in checked:
            if c.result.band in (Band.NO_KEY, Band.UNCLEAR):
                continue
            entries = [provenance.get(f"FY{filing.fiscal_year}.{key}", {}) for key in (c.field.our_keys or (c.field.name,))]
            reviewed = [e for e in entries if "confidence_ran" in e]
            if not reviewed:
                continue
            if any(not e["confidence_ran"] for e in reviewed):
                tallies["confidence not run"] += 1
            decisions = [e["decision"] for e in reviewed if e.get("decision")]
            if not decisions:
                continue
            tallies["flagged"] += 1
            decision = next((d for d in ("switched", "gap", "not run") if d in decisions), "kept")
            tallies[f"decision {decision}"] += 1
            if decision == "switched":
                tallies["switch right" if c.result.band is Band.PASS else "switch wrong"] += 1
    return tallies


def print_review_tallies(results: List[Tuple[IngestedFiling, List[CheckedField]]], layers: int) -> None:
    t = review_tallies(results, layers)
    print(f"Review (graded cells): flagged {t['flagged']}; kept {t['decision kept']}, switched {t['decision switched']} "
          f"(right {t['switch right']}, wrong {t['switch wrong']}), gapped {t['decision gap']}, "
          f"decision not run {t['decision not run']}; confidence not run {t['confidence not run']}")


def print_ungraded(results: List[Tuple[IngestedFiling, List[CheckedField]]], extractor: str, layers: int = 4) -> None:
    """The fields the Auditor reads that the key does not grade: maths-checked only, so a status tally, not a score."""
    names = [name for name, role in FIELD_ROLES.items() if not role.graded]
    print("Maths-checked, not graded:")
    for name in names:
        statuses = Counter()
        for filing, _ in results:
            entry = our_extraction(filing.ticker, filing.fiscal_year, extractor, layers).field_provenance.get(
                f"FY{filing.fiscal_year}.{name}", {})
            statuses[entry.get("status", "no status")] += 1
        print(f"  {name}: " + ", ".join(f"{k} {n}" for k, n in statuses.most_common()))


def _cases(results: List[Tuple[IngestedFiling, List[CheckedField]]]) -> List[Case]:
    return [
        Case(filing.ticker, filing.fiscal_year, c.group, c.field.name, c.ours, c.key, c.result.band, c.result.diff_pct)
        for filing, checked in results
        for c in checked
    ]


def _value(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:,.1f}"


def _change_line(change: Change) -> str:
    before, after = change.before, change.after
    values = f"ours {_value(before.ours)} -> {_value(after.ours)}, key {_value(before.key_value)}"
    if after.key_value != before.key_value:
        values += f" -> {_value(after.key_value)}"
    return f"  {after.label()}: {before.band.value} -> {after.band.value} ({values})"


def _print_diff(saved: Baseline, changes: Diff) -> None:
    before, after = changes.before, changes.after
    delta = "" if before.pct is None or after.pct is None else f" ({after.pct - before.pct:+.1f} pp)"
    print(f"vs baseline of {saved.run_on}: {before} -> {after}{delta}")
    for title, items in (
        ("REGRESSED (PASS -> FAIL)", changes.regressed),
        ("FIXED (FAIL -> PASS)", changes.fixed),
        ("WORSE (FAIL band up)", changes.worse),
        ("BETTER (FAIL band down)", changes.better),
        ("ANSWER KEY CHANGED (key value edited, or to or from NO KEY / UNCLEAR)", changes.key_changed),
    ):
        print(f"{title} ({len(items)}):")
        for change in items:
            print(_change_line(change))
    for title, cases in (("NEW CASES", changes.added), ("CASES GONE", changes.removed)):
        if cases:
            print(f"{title} ({len(cases)}): {', '.join(case.label() for case in cases)}")


def _print_drift(filing: IngestedFiling, cells: FilingCells, refresh: bool) -> None:
    user_agent = os.getenv("SEC_USER_AGENT")
    us_gaap, _ = us_gaap_facts(filing.ticker, user_agent, refresh=refresh,
                               company_cik=company_cik(filing.ticker, user_agent, False))
    for drift in key_drift(cells, us_gaap, filing.period_end):
        why = f": {drift.reason}" if drift.reason else ""
        print(f"  {_column(filing)} {drift.field}: key {_value(drift.key_value)} ({drift.status}) vs recipe "
              f"{_value(drift.recipe_value)}{why}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", help="only this company's filings")
    parser.add_argument("--extractor", choices=baseline.EXTRACTORS, default="names",
                        help="names: the Auditor's row-name extractor (default); tagged: the iXBRL-fact extractor")
    parser.add_argument("--layers", type=int, choices=(4, 6), default=4,
                        help="with --extractor tagged: 4 = tags, position, maths, backup (default); 6 = also the "
                             "confidence call and the decision (model answers cached)")
    parser.add_argument("--save-baseline", action="store_true", help="save this run as the baseline later runs compare with")
    parser.add_argument("--dev", action="store_true", help="only the dev-set companies (never part of a baseline)")
    parser.add_argument("--holdout", action="store_true", help="only the holdout companies (never part of a baseline)")
    parser.add_argument("--show-holdout-details", action="store_true", help="also print the holdout's details (the holdout is then no longer clean)")
    parser.add_argument("--key-drift", action="store_true", help="also list where the eval / dev key and the SEC tag recipes differ")
    parser.add_argument("--refresh-sec", action="store_true", help="with --key-drift: download the SEC files again")
    args = parser.parse_args()
    if args.layers != 4 and args.extractor != "tagged":
        parser.error("--layers 6 needs --extractor tagged")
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
    # A holdout filing is graded against the sealed key only; a run without one never reads it.
    sealed_key = key_for_run({t for t, _ in filings})

    results: List[Tuple[IngestedFiling, List[CheckedField]]] = []
    keys: Dict[str, FilingCells] = {}
    without_key: List[str] = []
    for ticker, fiscal_year in filings:
        if ticker in HOLDOUT:
            cells, key_name = cells_for(sealed_key, ticker, fiscal_year), "sealed key"
        else:
            cells, key_name = key_cells(ticker, fiscal_year), "answer key"
        if cells is None:
            without_key.append(f"{ticker} {fiscal_year}")
            continue
        with quiet_logs(hidden):
            filing = load_filing(ticker, fiscal_year)
            checked = check_filing(filing, cells, key_name, args.extractor, args.layers)
        keys[_column(filing)] = cells
        results.append((filing, checked))
    if without_key:
        print(f"No answer key yet, not graded ({len(without_key)}): {', '.join(without_key)} "
              "(build its slice: evals/extraction/answer_key/README.md)")
    if not results:
        raise SystemExit("No filing with an answer key to score.")

    if warning:
        print(warning)
    print()
    if not hidden:
        _print_grid(results)
        print()
    print(f"Extractor: {args.extractor}" + (f", layers {args.layers}" if args.extractor == "tagged" else ""))
    print_scores([(filing, c) for filing, checked in results for c in checked], hidden)
    if args.extractor == "tagged":
        print_gap_reasons([(filing, c) for filing, checked in results for c in checked])
        if args.layers == 6:
            print_review_tallies(results, args.layers)
        print_ungraded(results, args.extractor, args.layers)
    notice = missing_holdout_notice(scope, {ticker for ticker, _ in filings})
    if notice:
        print(notice)
    print()
    if hidden:
        print(HOLDOUT_HIDDEN)
    else:
        print(WHERE_LEGEND)
        _print_fails(results)

    if args.key_drift and not hidden:
        print()
        print("Key vs SEC tag recipes (report only, never scored):")
        for filing, _ in results:
            if filing.ticker not in HOLDOUT:
                _print_drift(filing, keys[_column(filing)], args.refresh_sec)

    cases = _cases(results)
    # A holdout run is not diffed: the baseline holds no holdout filing, so the diff would compare against nothing.
    if not hidden:
        print()
        saved = baseline.load(baseline.path_for(args.extractor, args.layers))
        if saved is None:
            print(f"No baseline saved yet at {baseline.path_for(args.extractor, args.layers)}.")
        else:
            _print_diff(saved, baseline.diff(saved, cases))
    if args.save_baseline:
        if without_key:
            raise SystemExit("--save-baseline needs every eval filing graded: build the missing slices first.")
        baseline.save(Baseline(date.today().isoformat(), tuple(cases)), baseline.path_for(args.extractor, args.layers))
        print(f"Saved this run as the baseline: {baseline.path_for(args.extractor, args.layers)}")


if __name__ == "__main__":
    main()
