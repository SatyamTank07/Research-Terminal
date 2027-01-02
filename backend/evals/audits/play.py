"""Today's Financial Auditor on a labelled filing, with every model reply read from disk.

The number extraction asks models too. Its replies are kept by the extraction evals; when one is missing, today's audit
cannot be rebuilt and nothing is run. The judge call is the only one this file can pay for, and only with `--pay`. The
summary call is never made: no score reads the summary.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.audits.play          # counts the missing judge calls, free
    docker exec research_terminal_backend python -m evals.audits.play --pay    # makes them (paid)
"""

import argparse
import functools
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

from sqlalchemy.exc import SQLAlchemyError

from app.agents.shared.llm_call import UnreadableReply
from app.agents.specialized.financial_auditor import FinancialAuditOutput, agent_financial_auditor
from app.agents.specialized.financial_auditor.judge import AuditProposal
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment, OneOffCandidate
from app.agents.specialized.supervisor.context import FilingCatalogError, load_filing_catalog
from evals.audits.labels import FilingLabels, load_labels
from evals.extraction.llm_cache import CACHE_DIR, cached
from evals.grounding.gateway import KeptPosts, balance, shown_to_admin


class NotPlayed(RuntimeError):
    """Today's Auditor cannot be rebuilt from what is on disk."""


class JudgeNotPaid(NotPlayed):
    """Only the judge's reply is missing."""


@dataclass(frozen=True)
class Played:
    """One run of today's Auditor and what its judge step held."""

    audit: FinancialAuditOutput
    pool: Mapping[str, str]  # the tables the judge was given, by chunk id
    proposal: AuditProposal
    rejected: Tuple[Dict[str, Any], ...] = ()  # proposed one-offs that our code turned down, each with its reason
    candidates: Optional[Tuple[OneOffCandidate, ...]] = None  # the amounts the judge was asked about; None: no list
    judge_unreadable: bool = False  # the kept replies hold no usable answer: the Auditor goes on without proposals

    @property
    def proposed(self) -> List[NormalizationAdjustment]:
        return self.proposal.adjustments

    @property
    def malformed_adjustments(self) -> int:
        """Proposed one-offs that our code could not read."""
        return self.proposal.malformed_adjustments


@dataclass
class _Seen:
    judge_was_reached: bool = False
    pool: Dict[str, str] = field(default_factory=dict)
    proposal: AuditProposal = field(default_factory=AuditProposal)
    rejected: Tuple[Dict[str, Any], ...] = ()
    candidates: Optional[Tuple[OneOffCandidate, ...]] = None
    unreadable: bool = False


def play(ticker: str, fiscal_year: int, available_years: Sequence[int], posts: KeptPosts) -> Played:
    seen = _Seen()

    class Auditor(agent_financial_auditor.FinancialAuditorAgent):
        def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]], listed: bool = False) -> str:
            if posts.unpaid_calls:
                raise NotPlayed
            seen.judge_was_reached = True
            try:
                return super()._run_judgement_llm(prompt, callbacks, listed)
            except UnreadableReply:
                seen.unreadable = True
                raise

        def _run_write_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
            raise LookupError("the summary is not scored")  # the Auditor then writes it in code

    gather, refine = agent_financial_auditor.gather_judge_evidence, agent_financial_auditor.refine_audit
    list_all = agent_financial_auditor.list_candidates

    def gathered(*args: Any) -> Any:
        evidence = gather(*args)
        seen.pool = dict(evidence.pool)
        return evidence

    def candidates(*args: Any) -> List[OneOffCandidate]:
        found = list_all(*args)
        seen.candidates = tuple(found)
        return found

    def refined(inputs: Any, baseline: Any, proposal: AuditProposal, *rest: Any) -> Dict[str, Any]:
        audit = refine(inputs, baseline, proposal, *rest)
        seen.proposal, seen.rejected = proposal, tuple(audit.get("rejected_normalization_adjustments") or ())
        return audit

    extract = functools.partial(agent_financial_auditor.extract_tagged, llm=cached(), cache_dir=CACHE_DIR)
    with posts.installed(), patch.object(agent_financial_auditor, "extract_tagged", extract), \
            patch.object(agent_financial_auditor, "gather_judge_evidence", gathered), \
            patch.object(agent_financial_auditor, "list_candidates", candidates), \
            patch.object(agent_financial_auditor, "refine_audit", refined):
        audit = Auditor().audit(ticker, fiscal_year, list(available_years))
    if posts.unpaid_calls and not seen.judge_was_reached:
        raise NotPlayed("a reply of the number extraction is not kept")
    if posts.unpaid_calls:
        raise JudgeNotPaid("the judge's reply to today's request is not kept")
    if posts.failed:
        raise NotPlayed(f"the judge call got no reply: {dict(posts.errors)}")
    return Played(audit, seen.pool, seen.proposal, seen.rejected, seen.candidates, seen.unreadable)


def play_kept(filing: FilingLabels) -> Played:
    """Never pays; raises `NotPlayed` with the reason when something is missing."""
    try:
        return play(filing.ticker, filing.fiscal_year, load_filing_catalog(filing.ticker), KeptPosts(pay=False))
    except (SQLAlchemyError, FilingCatalogError) as e:
        raise NotPlayed(f"the stored filing cannot be read ({type(e).__name__})") from e
    except ValueError as e:  # the Auditor's own refusal
        raise NotPlayed(f"today's Auditor gives no audit: {e}") from e


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pay", action="store_true", help="make the missing judge calls (paid)")
    args = parser.parse_args()
    logging.getLogger("finance_agent").setLevel(logging.CRITICAL)

    missing = []
    for filing in load_labels():
        try:
            play_kept(filing)
            print(f"{filing.name}: the judge's reply is kept")
        except JudgeNotPaid as e:
            missing.append(filing)
            print(f"{filing.name}: {e}")
        except NotPlayed as e:
            print(f"{filing.name}: cannot be played, {e}")
    if not missing:
        print("0 judge calls to pay")
        return 0
    before = balance()
    print(f"{len(missing)} judge call(s) to pay. Balance ${before:.4f}")
    if not args.pay:
        return 0
    for filing in missing:  # each was just played up to the judge call, so no other call is left to pay
        posts = KeptPosts(pay=True)
        try:
            with shown_to_admin(filing.ticker, "financial_auditor"):
                play(filing.ticker, filing.fiscal_year, load_filing_catalog(filing.ticker), posts)
        except NotPlayed as e:
            print(f"{filing.name}: {e}")
        print(f"{filing.name}: {posts.describe()}")
    after = balance()
    print(f"Spent ${before - after:.4f}, balance ${after:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
