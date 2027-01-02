"""Today's Risk Analyst on a labelled filing, with every model reply read from disk.

Only `--pay` can make the missing calls. The repair call depends on the first reply, so it is counted once that one is kept.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.risks.play          # which filings miss a reply, free
    docker exec research_terminal_backend python -m evals.risks.play --pay    # makes the missing calls (paid)
"""

import argparse
import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

from openai import APIError
from sqlalchemy.exc import SQLAlchemyError

from app.agents.shared.llm_call import parse_json_content
from app.agents.specialized.risk_analyst import RiskAnalystAgent, RiskAuditOutput
from app.agents.specialized.risk_analyst.modules.risk_inventory import read_risk_proposals
from app.agents.specialized.supervisor.context import FilingCatalogError, load_filing_catalog
from evals.grounding.gateway import KeptPosts, balance
from evals.grounding.replies import Reply
from evals.risks.labels import FilingLabels, load_labels
from evals.risks.trace import Replies


class NotPlayed(RuntimeError):
    """Today's Risk Analyst cannot be rebuilt from what is on disk."""


class NotPaid(NotPlayed):
    """Only a reply of the model is missing."""


@dataclass(frozen=True)
class Played:
    audit: RiskAuditOutput
    replies: Replies


class _Noted(RiskAnalystAgent):
    """Keeps the raw replies it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.judge: Optional[Reply] = None
        self.repair: Optional[Reply] = None
        self.asked_judge = self.asked_repair = False

    def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        self.asked_judge = True
        text = super()._run_judgement_llm(prompt, callbacks)
        self.judge = Reply(text, parse_json_content(text))
        return text

    def _run_repair_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        self.asked_repair = True
        text = super()._run_repair_llm(prompt, callbacks)
        self.repair = Reply(text, parse_json_content(text))
        return text


def play(ticker: str, fiscal_year: int, available_years: Sequence[int], posts: KeptPosts) -> Played:
    agent, refused = _Noted(), None
    with posts.installed():
        try:
            audit = agent.analyze(ticker, fiscal_year, available_fiscal_years=list(available_years))
        except APIError as e:  # the first call got no reply; the agent goes on by itself without a repair
            refused = e
    if posts.unpaid_calls:
        raise NotPaid("a reply to today's requests is not kept")
    if refused or posts.failed:
        raise NotPlayed(f"a call got no reply: {dict(posts.errors) or type(refused).__name__}")
    if agent.asked_judge and agent.judge is None:
        raise NotPlayed("the kept replies to the first call cannot be read")
    replies = [reply for reply in (agent.judge, agent.repair) if reply is not None]
    return Played(audit, Replies(
        agent.judge, agent.repair, complete=len(replies) == agent.asked_judge + agent.asked_repair,
        malformed=sum(read_risk_proposals(dict(reply.answer)).malformed for reply in replies)))


def play_kept(filing: FilingLabels) -> Played:
    """Never pays; raises `NotPlayed` with the reason when something is missing."""
    return _play(filing, KeptPosts(pay=False))


def _play(filing: FilingLabels, posts: KeptPosts) -> Played:
    try:
        return play(filing.ticker, filing.fiscal_year, load_filing_catalog(filing.ticker), posts)
    except (SQLAlchemyError, FilingCatalogError) as e:
        raise NotPlayed(f"the stored filing cannot be read ({type(e).__name__})") from e


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pay", action="store_true", help="make the missing calls (paid)")
    args = parser.parse_args()
    logging.getLogger("finance_agent").setLevel(logging.CRITICAL)

    missing = []
    for filing in load_labels():
        posts = KeptPosts(pay=False)
        try:
            _play(filing, posts)
            print(f"{filing.name}: every reply is kept")
        except NotPaid:
            missing.append(filing)
            print(f"{filing.name}: {posts.describe()}")
        except NotPlayed as e:
            print(f"{filing.name}: cannot be played, {e}")
    if not missing:
        print("nothing to pay")
        return 0
    before = balance()
    print(f"{len(missing)} filing(s) with a call to pay. Balance ${before:.4f}")
    if not args.pay:
        return 0
    failed = False
    for filing in missing:
        posts = KeptPosts(pay=True)
        try:
            _play(filing, posts)
        except NotPlayed as e:
            failed = True
            print(f"{filing.name}: {e}")
        print(f"{filing.name}: {posts.describe()}")
    after = balance()
    print(f"Spent ${before - after:.4f}, balance ${after:.4f}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
