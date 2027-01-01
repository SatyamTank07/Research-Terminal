"""Does the Strategist find the moats a 10-K really supports? Scores the saved reports against the answer key.

Free: no model is called. The scores come from files alone. Where a missed moat was lost, and whether the reports are out
of date, also needs the stored filings; without the database both are "unknown".

Usage (inside the backend container):
    docker exec finance_agent python -m evals.moats.run
    docker exec finance_agent python -m evals.moats.run --only KO
"""

import argparse
import logging
from typing import Dict, List, Optional, Sequence

from sqlalchemy.exc import SQLAlchemyError

from app.agents.specialized.business_strategist import BusinessMoatOutput
from evals.grounding.checks import filing_text
from evals.grounding.reports import load_report
from evals.moats.labels import COMPANY, SUPPORTED, FilingLabels, load_labels, misplaced_quotes
from evals.moats.score import (
    FEW,
    MISSED,
    NOT_JUDGED,
    NOT_SCORED,
    RIGHT,
    WRONG,
    Result,
    grade,
    judge,
    proposed_moats,
    reported_moats,
    score,
)
from evals.moats.trace import Replay, Reply, freshness, kept_reply, replay, where_lost


def saved_moat(filing: FilingLabels) -> Optional[BusinessMoatOutput]:
    """The Strategist's part of the saved report on this very filing."""
    report = load_report(filing.ticker)
    return report.outputs.get("business_moat") if report is not None and report.fiscal_year == filing.fiscal_year else None


def describe_filing(filing: FilingLabels, moat: BusinessMoatOutput, results: Sequence[Result], reply: Optional[Reply],
                    played: Optional[Replay]) -> List[str]:
    lines = [f"\n== {filing.name} ==", f"  report: {freshness(filing, moat, played)}"]
    for result in results:
        if result.outcome in (RIGHT, WRONG, NOT_JUDGED, NOT_SCORED) and result.claim is not None:
            lines.append(f"  {result.outcome}: {_name(result)}{_why(result)}")
            lines += [f'      its quote: "{quote}"' for quote in result.claim.quotes]
        elif result.outcome == MISSED:
            lines.append(f"  MISSED: {_name(result)}, {where_lost(result.label, filing, moat, reply, played)}")
        elif result.outcome == NOT_SCORED:
            lines.append(f"  {NOT_SCORED}: {_name(result)} (not reported)")
    if reply is None:
        return [*lines, "  proposed but dropped by our checks: unknown, no kept reply belongs to this report"]
    kept = {(r.scope, r.moat) for r in results if r.claim is not None}
    dropped = {(c.scope, c.moat): judge(c, filing) for c in proposed_moats(reply.answer, filing) if (c.scope, c.moat) not in kept}
    told = {RIGHT: "the key supports it", WRONG: "the key does not support it", NOT_JUDGED: "no segment of the key",
            NOT_SCORED: "debatable"}
    return lines + [f"  proposed but dropped by our checks: {_name(r)} ({told[r.outcome]})" for r in dropped.values()]


def _name(result: Result) -> str:
    return f"{result.scope}, {result.moat}"


def _why(result: Result) -> str:
    if result.outcome == NOT_JUDGED:
        return " (no segment of the key)"
    if result.outcome == WRONG:
        return f" ({result.label.reason if result.label else 'the reader found no proof for it'})"
    return ""


def describe_totals(results: Sequence[Result], filings: Sequence[FilingLabels]) -> List[str]:
    lines: List[str] = []
    for title, company in (("Company moats", True), ("Segment moats", False)):
        lines += [f"\n{title}", *score([r for r in results if (r.scope == COMPANY) == company]).describe()]
    labels = [label for filing in filings for label in filing.labels]
    supported = sum(label.verdict == SUPPORTED for label in labels)
    lines.append(f"\n{len(filings)} filing(s), {len(labels)} labels, {supported} of them supported.")
    if supported < FEW:
        lines.append(f"Too few to judge the Strategist by: a score needs at least {FEW} supported moats.")
    unchecked = sum(not label.user_checked for label in labels)
    if unchecked:
        lines.append(f"{unchecked} label(s) not yet checked by the user.")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", metavar="TICKER", help="score one labelled company")
    args = parser.parse_args()
    logging.getLogger("finance_agent").setLevel(logging.CRITICAL)

    filings = [f for f in load_labels() if not args.only or f.ticker == args.only.upper()]
    if not filings:
        parser.error(f"{args.only} has no labels")
    database = True
    try:
        chunk_text = filing_text()
        for problem in (p for filing in filings for p in misplaced_quotes(filing, chunk_text)):
            print(f"LABEL PROBLEM {problem}")
    except SQLAlchemyError as e:
        database = False
        print(f"The stored filings cannot be read ({type(e).__name__}).")

    scored: Dict[str, List[Result]] = {}
    for filing in filings:
        moat = saved_moat(filing)
        if moat is None:
            print(f"\n== {filing.name} ==\n  not scored: no saved Strategist result for this filing")
            continue
        results = scored[filing.name] = grade(filing, reported_moats(moat, filing))
        reply = kept_reply(moat)
        played = replay(filing.ticker, filing.fiscal_year, reply) if reply is not None and database else None
        print("\n".join(describe_filing(filing, moat, results, reply, played)))
    if not scored:
        return 1
    print("\n".join(describe_totals([r for results in scored.values() for r in results],
                                    [f for f in filings if f.name in scored])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
