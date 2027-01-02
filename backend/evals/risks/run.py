"""Does the Risk Analyst pick the risks a careful analyst would pick?

Free: no model is called. Today's Risk Analyst is run again on the replies that `evals.risks.play --pay` has kept. When a
reply is missing, or the database is, the saved report is scored instead and the output says so. A result holding a risk
that nobody has matched to a label yet is not scored: its open risks are printed, to be added to matches.json.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.risks.run
    docker exec research_terminal_backend python -m evals.risks.run --only BMY
    docker exec research_terminal_backend python -m evals.risks.run --save-baseline
"""

import argparse
import json
import logging
from typing import List, Optional, Sequence, Tuple

from sqlalchemy.exc import SQLAlchemyError

from app.agents.specialized.risk_analyst import RiskAnalystAgent, RiskAuditOutput
from app.agents.specialized.supervisor.context import FilingCatalogError, load_filing_catalog
from evals.filing_quotes import stored_chunks
from evals.grounding.reports import load_report
from evals.judgement_baseline import Judged, finish, key_version
from evals.risks import baseline
from evals.risks.labels import LABELS, NOT_WORTH_LISTING, FilingLabels, RiskLabel, load_labels, misplaced_quotes
from evals.risks.matches import Matches, RiskText, load_matches, unmatched
from evals.risks.play import NotPlayed, play_kept
from evals.risks.score import (
    DUPLICATE,
    GENERIC,
    MAIN_THREAT_RANKS,
    NO_LABEL,
    RIGHT,
    FilingScore,
    Result,
    describe_scores,
    grade,
    too_few,
)
from evals.risks.trace import (
    INCOMPLETE,
    Replay,
    Replies,
    freshness,
    kept_replies,
    proposed_risks,
    replay,
    risk_texts,
    what_our_code_did,
    where_lost,
)


def saved_risks(filing: FilingLabels) -> Optional[RiskAuditOutput]:
    """The Risk Analyst's part of the saved report on this very filing."""
    report = load_report(filing.ticker)
    return report.outputs.get("risk_audit") if report is not None and report.fiscal_year == filing.fiscal_year else None


def audit_to_score(filing: FilingLabels) -> Tuple[Optional[RiskAuditOutput], Replies, Optional[str]]:
    """Today's result when its replies are kept, else the saved report's; with the replies behind it and, for a saved
    report, why it had to be that one."""
    try:
        today = play_kept(filing)
        return today.audit, today.replies, None
    except NotPlayed as e:
        saved = saved_risks(filing)
        return saved, Replies(None, None, False) if saved is None else kept_replies(saved), str(e)


def played_again(filing: FilingLabels, replies: Replies) -> Optional[Replay]:
    """Today's Risk Analyst on the kept replies; None when the first reply or the list of stored years is missing."""
    if replies.judge is None:
        return None
    try:
        years = load_filing_catalog(filing.ticker)
    except (SQLAlchemyError, FilingCatalogError):
        return None
    return replay(filing.ticker, filing.fiscal_year, years, replies)


def describe_filing(score: FilingScore, audit: RiskAuditOutput, matches: Matches, replies: Replies,
                    played: Optional[Replay], not_today: Optional[str]) -> List[str]:
    source = ("today's Risk Analyst, replayed from kept replies" if not_today is None else
              f"THE SAVED REPORT, {not_today}\nsaved report: {freshness(score.filing, audit, replies, played)}")
    lines = [f"\n== {score.filing.name} ==", f"scored: {source}"]
    lines += describe_scores([score])
    lines.append(f"  main threat: {_main_threat(score)}")
    lines += [f"      the report's note: {note}" for note in audit.data_quality.notes if note.startswith("Primary threat re-pointed")]
    for outcome in (RIGHT, DUPLICATE, GENERIC, NO_LABEL):
        lines += [f"  {outcome.upper()}: {_risk(result, origin(result, replies))}"
                  for result in score.results if result.outcome == outcome]
    lines += [f"  MISSED: {_label(label)}\n      {where_lost(label, audit, matches, replies, played)}" for label in score.missed]
    lines += [f"  debatable, not in recall: {_label(label)}, {'reported' if held else 'not reported'}"
              for label, held in score.debatable]
    for text in dict.fromkeys(replies.proposals()):
        if text not in risk_texts(audit):
            name = (matches[text].label or NO_LABEL) if text in matches else _to_match(text)
            lines.append(f"  proposed, not in the report: '{text[0]}' -> {name}; our code {what_our_code_did(text, audit, played)}")
    if not replies.complete:
        lines.append(f"  proposed, not in the report: unknown, {INCOMPLETE}")
    return lines


def _main_threat(score: FilingScore) -> str:
    threat = score.main_threat
    if threat is None:
        return "the report names none"
    told = {True: f"yes, one of the first {MAIN_THREAT_RANKS} top labels", False: f"no, not one of the first {MAIN_THREAT_RANKS} top labels",
            None: "not judged, it fits no label"}
    return f"{threat.risk.risk_id} '{threat.risk.risk_title}' -> {_label(threat.label)}: {told[score.main_threat_is_right]}"


def _label(label: Optional[RiskLabel]) -> str:
    if label is None:
        return NO_LABEL
    group = label.group if label.group == NOT_WORTH_LISTING else f"{label.group}{f' {label.rank}' if label.rank else ''}"
    return f"{label.name} ({group}{', debatable' if label.debatable else ''})"


def _risk(result: Result, source: str) -> str:
    other = ", ".join(name or NO_LABEL for name in result.match.could_be)
    unsure = f", UNSURE MATCH (or {other})" if result.match.unsure else ""
    return f"{result.risk.risk_id} '{result.risk.risk_title}' -> {_label(result.label)}{unsure}, {source}\n      {result.match.reason}"


def origin(result: Result, replies: Replies) -> str:
    """Which call of the model proposed a reported risk."""
    for name, reply in (("first call", replies.judge), ("repair call", replies.repair)):
        if reply is not None and result.match.text in proposed_risks(reply):
            return f"from the {name}"
    return "unknown which call proposed it"


def describe_unmatched(filing: FilingLabels, audit: RiskAuditOutput, matches: Matches) -> List[str]:
    """The reported risks without a match, ready to be copied into matches.json once a reader has decided them."""
    lines = [f"\n== {filing.name} ==", "  not scored: the report holds risks that are not matched to a label yet"]
    return lines + [f"  {_to_match(text)}" for text in unmatched(risk_texts(audit), matches)]


def _to_match(text: RiskText) -> str:
    return "TO MATCH " + json.dumps({"title": text[0], "summary": text[1]}, ensure_ascii=False)


def describe_totals(scores: Sequence[FilingScore], matches: Sequence[Matches]) -> List[str]:
    lines = ["\n== all filings ==", *describe_scores(scores)] if len(scores) > 1 else [""]
    few = too_few(scores)
    lines += [few] if few else []
    lines.append("  \"Right\" is about the choice of the risk: whether its quote proves it is graded in evals.grounding.")
    labels = sum(not label.user_checked for score in scores for label in score.filing.labels)
    pairs = [match for held in matches for match in held.values()]
    if labels:
        lines.append(f"  {labels} label(s) not yet checked by the user")
    unchecked = sum(not match.user_checked for match in pairs)
    unsure = sum(result.match.unsure for score in scores for result in score.results)
    if unchecked:
        lines.append(f"  {unchecked} match(es) not yet checked by the user")
    if unsure:
        lines.append(f"  {unsure} match(es) marked unsure: the risk mixes topics and could belong to another label")
    return lines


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

    scores: List[FilingScore] = []
    judged = Judged(RiskAnalystAgent().model_name, key_version(LABELS))
    for filing in filings:
        chunks = stored_chunks(filing.ticker, filing.fiscal_year)
        for problem in misplaced_quotes(filing, chunks) if chunks else ():
            print(f"LABEL PROBLEM {problem}")
            judged.doubts.append(problem)
        (audit, replies, not_today), known = audit_to_score(filing), matches[filing.name]
        if not_today is not None:
            judged.blocked[filing.name] = f"today's Risk Analyst cannot be replayed, {not_today}"
        if audit is None or audit.data_quality.coverage_mode == "not_provided":
            why = "no saved risk result" if audit is None else "the 10-K gives no risk factors"
            print(f"\n== {filing.name} ==\n  not scored: {why}")
            judged.blocked.setdefault(filing.name, why)
            continue
        if unmatched(risk_texts(audit), known):
            print("\n".join(describe_unmatched(filing, audit, known)))
            judged.blocked.setdefault(filing.name, "it holds risks that are not matched to a label yet")
            continue
        played = played_again(filing, replies) if chunks else None
        scores.append(grade(filing, audit, known))
        print("\n".join(describe_filing(scores[-1], audit, known, replies, played, not_today)))
        if filing.name not in judged.blocked:
            judged.filings[filing.name] = baseline.graded(scores[-1])
        if not all(entry.user_checked for entry in (*filing.labels, *known.values())):
            judged.doubts.append(f"{filing.name}: a label or match is not checked by the user")
    if not scores:
        return 1
    print("\n".join(describe_totals(scores, [matches[score.filing.name] for score in scores])))
    judged.scores = baseline.scores(scores)
    return finish(judged, baseline.BASELINE, args.save_baseline)


if __name__ == "__main__":
    raise SystemExit(main())
