"""How much do the models make up, and does what the report keeps hold up?

By default nothing is paid: reports on disk are scored, and the missing ones are played without the model to count their
calls. Known and unseen companies are scored apart: prompts were written with the known ones in view.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.grounding.run                    # dry run: score, count the missing calls
    docker exec research_terminal_backend python -m evals.grounding.run --only KO --pay    # one report (paid)
    docker exec research_terminal_backend python -m evals.grounding.run --pay              # every missing report (paid)
    docker exec research_terminal_backend python -m evals.grounding.run --rerun            # play them again from the kept replies
    docker exec research_terminal_backend python -m evals.grounding.run --sheet            # add new quotes to grades.json
    docker exec research_terminal_backend python -m evals.grounding.run --save-baseline
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from app.services.langfuse_service import flush_langfuse, is_langfuse_configured
from evals.grounding.checks import ChunkText, filing_text
from evals.grounding.companies import KNOWN, UNSEEN, unseen_companies
from evals.grounding.gateway import KeptPosts, balance
from evals.grounding.grades import add_to_sheet, grade_quotes, kept_quotes, read_sheet, sampled_sentences
from evals.grounding.produce import missing_outputs, produce
from evals.grounding.reports import StoredReport, load_report
from evals.grounding.score import describe, score, to_baseline, worse_than

BASELINE = Path(__file__).resolve().parents[1] / "baselines" / "grounding.json"


def pick_unseen(order: Sequence[str]) -> Tuple[List[str], List[str]]:
    """The first companies of the draw, and those passed over because their report lacks a part."""
    picked: List[str] = []
    replaced: List[str] = []
    for ticker in order:
        if len(picked) == UNSEEN:
            break
        report = load_report(ticker)
        (replaced if report is not None and missing_outputs(report) else picked).append(ticker)
    return picked, replaced


def groups() -> Tuple[Dict[str, List[str]], List[str]]:
    unseen, replaced = pick_unseen(unseen_companies())
    return {"known": list(KNOWN), "unseen": unseen}, replaced


def run_missing(tickers: Sequence[str], pay: bool, rerun: bool) -> List[str]:
    """Runs the reports not on disk yet (all of them with `rerun`); returns the companies that gave none."""
    todo = [ticker for ticker in tickers if rerun or load_report(ticker) is None]
    if not todo:
        return []
    posts, before = KeptPosts(pay=pay), balance()
    kept, lost = produce(todo, posts)
    print(f"Reports to run: {', '.join(todo)}\nCalls: {posts.describe()}")
    if not pay:
        print(f"Balance: ${before:.2f}")
        return list(lost)
    after = balance()
    print(f"Spent ${before - after:.3f}, balance ${after:.2f}")
    for ticker, why in lost.items():
        print(f"{ticker} was not kept: {why}. Run the same command again: only the missing calls are paid.")
    for report in kept:
        if missing_outputs(report):
            print(f"{report.ticker} is incomplete, without {', '.join(missing_outputs(report))}: {' '.join(report.notes)}")
    if is_langfuse_configured():
        flush_langfuse()
    return list(lost)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pay", action="store_true", help="make the missing calls (paid)")
    parser.add_argument("--only", metavar="TICKER", help="run and score one company of the set")
    parser.add_argument("--rerun", action="store_true", help="play reports already on disk again")
    parser.add_argument("--sheet", action="store_true", help="add the quotes and sentences to grade to grades.json")
    parser.add_argument("--save-baseline", action="store_true")
    args = parser.parse_args()
    logging.getLogger("finance_agent").setLevel(logging.CRITICAL)

    sets, replaced = groups()
    if args.only:
        sets = {name: [t for t in tickers if t == args.only.upper()] for name, tickers in sets.items()}
        if not any(sets.values()):
            parser.error(f"{args.only} is not one of the companies")
    lost = run_missing([ticker for tickers in sets.values() for ticker in tickers], args.pay, args.rerun)
    if args.rerun and lost:
        print(f"\nNothing is scored: the reports on disk for {', '.join(lost)} are from before this run.")
        return 1
    if not args.only:  # a company just found incomplete has its next one in the draw
        sets, replaced = groups()
    if replaced:
        print(f"Replaced, because the report could not be completed: {', '.join(replaced)}")

    chunk_text = filing_text()
    stored = {name: [r for r in map(load_report, tickers) if r is not None] for name, tickers in sets.items()}
    waiting = [t for name, tickers in sets.items() for t in tickers if t not in {r.ticker for r in stored[name]}]
    if args.sheet:
        reports = [r for group in stored.values() for r in group]
        added = add_to_sheet([q for r in reports for q in kept_quotes(r, chunk_text)], sampled_sentences(reports))
        print(f"{added} new entries in the grading sheet.")
    baseline = report_groups(stored, chunk_text)
    if waiting:
        print(f"\nNo report yet: {', '.join(waiting)}")
    if args.save_baseline:
        if args.only or waiting or any(group["ungraded"] for group in baseline.values()):
            parser.error("a baseline needs every company's report and every quote graded")
        saved = {name: {k: v for k, v in group.items() if k != "ungraded"} for name, group in baseline.items()}
        BASELINE.write_text(json.dumps({**saved, "replaced": replaced}, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved {BASELINE.name}")
    return 0


def report_groups(stored: Dict[str, List[StoredReport]], chunk_text: ChunkText) -> Dict[str, dict]:
    sheet = read_sheet()
    before = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    found = {}
    for name, reports in stored.items():
        if not reports:
            continue
        total = score(reports, chunk_text)
        grades = grade_quotes([q for r in reports for q in kept_quotes(r, chunk_text)], sheet)
        print(f"\n== {name} companies ==\n" + "\n".join(describe(total, grades)))
        found[name] = {**to_baseline(total, grades), "ungraded": grades.waiting}
        if name in before and before[name]["companies"] != total.tickers:
            print(f"  not compared with the baseline, which holds {', '.join(before[name]['companies'])}")
        elif name in before:
            worse = worse_than(found[name], before[name])
            print("  against the baseline: " + ("; ".join(worse) if worse else "no rate is worse"))
    return found


if __name__ == "__main__":
    raise SystemExit(main())
