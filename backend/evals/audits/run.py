"""Does the Auditor take the right one-offs out of earnings, and warn only when there is a reason to?

Free: no model is called. Today's Auditor is run again on the judge replies that `evals.audits.play --pay` has kept. When
a reply is missing, the saved report is scored instead and the output says so. An audit holding an item that nobody has
matched to a label yet gets no one-off score: its open items are printed, to be added to matches.json.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.audits.run
    docker exec research_terminal_backend python -m evals.audits.run --only KO
    docker exec research_terminal_backend python -m evals.audits.run --save-baseline
"""

import argparse
import json
import logging
from typing import Any, List, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor import FinancialAuditOutput, FinancialAuditorAgent
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from evals.audits import baseline
from evals.audits.flags import FlagResult, describe_flag, describe_flag_scores, grade_flags
from evals.audits.labels import LABELS, FilingLabels, OneOffLabel, load_labels, misplaced_quotes
from evals.audits.matches import FilingMatches, Match, fingerprint, load_matches, match_of, unmatched
from evals.audits.one_offs import (
    OUTCOMES,
    OneOffScore,
    Result,
    describe_margins,
    describe_scores,
    grade,
    holds_of,
    reported_items,
    too_few,
)
from evals.audits.play import JudgeNotPaid, NotPlayed, Played, play_kept
from evals.audits.trace import lost_proposals, rejection, where_lost
from evals.filing_quotes import stored_chunks
from evals.grounding.reports import load_report
from evals.judgement_baseline import Judged, finish, key_version

Source = Tuple[Optional[FinancialAuditOutput], Optional[Played], str]  # the audit to score, its replay, and what it is


def audit_to_score(filing: FilingLabels) -> Source:
    """Today's audit when its replies are kept, else the saved report's."""
    try:
        played = play_kept(filing)
        return played.audit, played, "today's Auditor, replayed from kept replies"
    except NotPlayed as e:
        why, outdated = str(e), isinstance(e, JudgeNotPaid)
    report = load_report(filing.ticker)
    saved = report.outputs.get("financial_audit") if report is not None and report.fiscal_year == filing.fiscal_year else None
    state = "OUT OF DATE" if outdated else "MAYBE OUT OF DATE"
    return saved, None, f"THE SAVED REPORT, {state}: {why}"


def describe_one_offs(score: OneOffScore, matches: FilingMatches, played: Optional[Played]) -> List[str]:
    lines = ["One-offs", *describe_scores([score]), *describe_margins(score)]
    for outcome in OUTCOMES:
        for result in score.results:
            if result.outcome == outcome:
                lines += [f"  {outcome.upper()}: {_result(result, score.filing)}", f"      {result.match.reason}"]
                lines += [f"      ERROR, {error}" for error in result.errors]
                lines += [f"      tax: {result.tax_error}"] if result.tax_error else []
    lines += [f"  MISSED: {_label(label)}\n      {where_lost(label, score.filing, matches, played)}" for label in score.missed]
    for item in lost_proposals(played) if played is not None else ():
        match = match_of(item, score.filing, matches)
        belongs = _to_match(item) if match is None else _held(match, score.filing)
        lines.append(f"  proposed, rejected by our code: {_item(item)} -> {belongs}; {rejection(item, played)}")
    return lines


def _result(result: Result, filing: FilingLabels) -> str:
    how = "matched by code" if result.match.by_code else "matched by a reader"
    unsure = f", UNSURE: {result.match.unsure}" if result.match.unsure else ""
    return f"{_item(result.item)} -> {_held(result.match, filing)} [{how}{unsure}]"


def _item(item: NormalizationAdjustment) -> str:
    return f"FY{item.fiscal_year} '{item.label}' {item.amount:,.0f}"


def _held(match: Match, filing: FilingLabels) -> str:
    """The labels of a match, each with the part of its amount that the item holds."""
    told = []
    for held, label in zip(match.holds, holds_of(match, filing)):
        part = f"{label.amount:,.0f}" if held.amount is None else f"{held.amount:,.0f} of {label.amount:,.0f}"
        told.append(f"{label.name} ({label.verdict}{', small' if label.small else ''}, {part})")
    return " + ".join(told) or "no label fits"


def _label(label: OneOffLabel) -> str:
    return f"FY{label.fiscal_year} {label.name}, {label.amount:,.0f}, {label.effect} earnings, {label.place}"


def describe_unmatched(items: Sequence[NormalizationAdjustment], played: Optional[Played]) -> List[str]:
    lines = ["One-offs", "  not scored: the audit holds items that are not matched to a label yet"]
    lines += [f"  {_to_match(item)}" for item in items]
    return lines + ([f"  tables shown to the model: {fingerprint(played.pool)}"] if played is not None else [])


def _to_match(item: NormalizationAdjustment) -> str:
    return "TO MATCH " + json.dumps({"fiscal_year": item.fiscal_year, "item": item.label, "amount": item.amount}, ensure_ascii=False)


def describe_unlabelled(audit: FinancialAuditOutput) -> List[str]:
    items = reported_items(audit)
    taken = [f"  taken out, not scored: {_item(item)}, {item.direction.replace('_', ' ')}" for item in items]
    return ["One-offs", "  not labelled for this filing", *taken]


def describe_totals(filings: Sequence[FilingLabels], scores: Sequence[OneOffScore], flags: Sequence[FlagResult],
                    matches: Sequence[FilingMatches]) -> List[str]:
    lines = ["\n== all filings =="]
    if scores:
        few = too_few(scores)
        lines += ["One-offs", *describe_scores(scores), *([few] if few else [])]
    lines += ["Flags, latest year", *describe_flag_scores(flags),
              f"  a trial, not a reliable score: {len(filings)} filing(s), {len(flags)} questions"]
    lines += _unchecked("label(s)", [label for filing in filings for label in (*filing.one_offs, *filing.flags)])
    lines += _unchecked("match(es) by a reader", [match for held in matches for match in held.items.values()])
    lines += _unchecked("row(s) found by a reader", [row for held in matches for row in held.rows])
    by_code = sum(result.match.by_code for score in scores for result in score.results)
    return lines + ([f"  {by_code} match(es) made by code"] if by_code else [])


def _unchecked(what: str, entries: Sequence[Any]) -> List[str]:
    open_ones = sum(not entry.user_checked for entry in entries)
    return [f"  {open_ones} {what} not yet checked by the user"] if open_ones else []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", metavar="TICKER", help="score one labelled company")
    parser.add_argument("--save-baseline", action="store_true", help="keep the results of all labelled companies in git")
    args = parser.parse_args()
    if args.only and args.save_baseline:
        parser.error("a baseline holds every labelled company")
    logging.getLogger("finance_agent").setLevel(logging.CRITICAL)

    filings = load_labels()
    matches = load_matches(filings)
    filings = [f for f in filings if not args.only or f.ticker == args.only.upper()]
    if not filings:
        parser.error(f"{args.only} has no labels")

    scored: List[FilingLabels] = []
    scores: List[OneOffScore] = []
    flags: List[FlagResult] = []
    judged = Judged(FinancialAuditorAgent().judge_model, key_version(LABELS))
    for filing in filings:
        chunks = stored_chunks(filing.ticker, filing.fiscal_year)
        for problem in misplaced_quotes(filing, chunks) if chunks else ():
            print(f"LABEL PROBLEM {problem}")
            judged.doubts.append(problem)
        audit, played, source = audit_to_score(filing)
        print(f"\n== {filing.name} ==\nscored: {source if audit is not None else f'nothing, there is no saved audit either ({source})'}")
        if played is None:
            judged.blocked[filing.name] = f"today's Auditor cannot be replayed ({source})"
        if audit is None:
            continue
        scored.append(filing)
        known, scored_one_offs = matches[filing.name], None
        open_items = unmatched(reported_items(audit), filing, known) if filing.one_offs else []
        if not filing.one_offs:
            print("\n".join(describe_unlabelled(audit)))
        elif open_items:
            judged.blocked.setdefault(filing.name, "it holds items that are not matched to a label yet")
            print("\n".join(describe_unmatched(open_items, played)))
        else:
            scored_one_offs = grade(filing, audit, known)
            scores.append(scored_one_offs)
            print("\n".join(describe_one_offs(scored_one_offs, known, played)))
        results = grade_flags(filing, audit)
        flags += results
        print("\n".join(["Flags, latest year", *describe_flag_scores(results), *(line for r in results for line in describe_flag(r))]))
        if filing.name not in judged.blocked:
            judged.filings[filing.name] = baseline.graded(scored_one_offs, results)
    if not scored:
        return 1
    print("\n".join(describe_totals(scored, scores, flags, [matches[filing.name] for filing in scored])))
    judged.scores = baseline.scores(scores, flags)
    judged.doubts += [f"{filing.name}: a label or match is not checked by the user"
                      for filing in scored if not _all_checked(filing, matches[filing.name])]
    return finish(judged, baseline.BASELINE, args.save_baseline)


def _all_checked(filing: FilingLabels, matches: FilingMatches) -> bool:
    return all(entry.user_checked for entry in (*filing.one_offs, *filing.flags, *matches.items.values(), *matches.rows))


if __name__ == "__main__":
    raise SystemExit(main())
