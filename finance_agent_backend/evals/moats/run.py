"""Does the Strategist find the moats a 10-K really supports? Scores the saved reports against the answer key.

Free: no model is called. The scores come from files alone. Whether the reports are out of date, and whether the model had
been given the proof of a missed moat, also needs the stored filings; without the database both are "unknown".

Usage (inside the backend container):
    docker exec finance_agent python -m evals.moats.run
    docker exec finance_agent python -m evals.moats.run --only KO
"""

import argparse
import logging
from typing import List, Optional, Sequence

from sqlalchemy.exc import SQLAlchemyError

from app.agents.specialized.business_strategist import BusinessMoatOutput, FilingChunk
from app.agents.specialized.business_strategist.context import load_filing_chunks
from evals.grounding.reports import load_report
from evals.moats.labels import COMPANY, SUPPORTED, FilingLabels, load_labels, misplaced_quotes
from evals.moats.score import (
    MISSED,
    NOT_ASKED,
    NOT_JUDGED,
    NOT_SCORED,
    RIGHT,
    WRONG,
    Result,
    grade,
    judge,
    proposed_moats,
    score,
)
from evals.moats.trace import Replay, Reply, freshness, kept_reply, replay, where_lost


def saved_moat(filing: FilingLabels) -> Optional[BusinessMoatOutput]:
    """The Strategist's part of the saved report on this very filing."""
    report = load_report(filing.ticker)
    return report.outputs.get("business_moat") if report is not None and report.fiscal_year == filing.fiscal_year else None


def stored_chunks(filing: FilingLabels) -> List[FilingChunk]:
    """The stored filing; empty, and said so, when the database does not give it."""
    try:
        chunks = load_filing_chunks(filing.ticker, filing.fiscal_year)
    except SQLAlchemyError as e:
        print(f"\n{filing.name}: the stored filing cannot be read ({type(e).__name__})")
        return []
    if not chunks:
        print(f"\n{filing.name}: the filing is not stored")
    return chunks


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
        elif result.outcome == NOT_ASKED:
            lines.append(f"  {NOT_ASKED}, not scored: {_name(result)} (our code did not find this segment in the filing)")
    if reply is None:
        return [*lines, "  proposed but dropped by our checks: unknown, no kept reply belongs to this report"]
    kept = {(r.scope, r.moat) for r in results if r.claim is not None}
    dropped = {(c.scope, c.moat): judge(c, filing) for c in proposed_moats(reply.answer, filing, moat)
               if (c.scope, c.moat) not in kept}
    told = {RIGHT: "the key supports it", WRONG: "the key does not support it", NOT_JUDGED: "not in the key",
            NOT_SCORED: "debatable"}
    return lines + [f"  proposed but dropped by our checks: {_name(r)} ({told[r.outcome]})" for r in dropped.values()]


def _name(result: Result) -> str:
    return f"{result.scope}, {result.moat}"


def _why(result: Result) -> str:
    if result.outcome == NOT_JUDGED:
        return " (not in the key)"
    if result.outcome == WRONG:
        return f" ({result.label.reason if result.label else 'the reader found no proof for it'})"
    return ""


def describe_totals(results: Sequence[Result], filings: Sequence[FilingLabels]) -> List[str]:
    lines: List[str] = []
    for title, company in (("Company moats", True), ("Segment moats", False)):
        lines += [f"\n{title}", *score([r for r in results if (r.scope == COMPANY) == company]).describe()]
    labels = [label for filing in filings for label in filing.labels]
    supported = sum(label.verdict == SUPPORTED for label in labels)
    lines.append(f"\n{len(filings)} filing(s), {len(labels)} labels, {supported} of them supported. \"Right\" is about the moat "
                 "itself: whether its quote proves it is graded in evals.grounding.")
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

    scored: List[FilingLabels] = []
    results: List[Result] = []
    for filing in filings:
        chunks = stored_chunks(filing)
        for problem in misplaced_quotes(filing, chunks) if chunks else ():
            print(f"LABEL PROBLEM {problem}")
        moat = saved_moat(filing)
        if moat is None:
            print(f"\n== {filing.name} ==\n  not scored: no saved Strategist result for this filing")
            continue
        if moat.data_quality.llm_status != "ok":
            print(f"\n== {filing.name} ==\n  not scored: the Strategist got no answer (model call: {moat.data_quality.llm_status})")
            continue
        found = grade(filing, moat)
        reply = kept_reply(moat)
        played = replay(filing.ticker, filing.fiscal_year, reply) if reply is not None and chunks else None
        print("\n".join(describe_filing(filing, moat, found, reply, played)))
        scored.append(filing)
        results += found
    if not scored:
        return 1
    print("\n".join(describe_totals(results, scored)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
