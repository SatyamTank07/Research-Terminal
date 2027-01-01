"""Follows a risk back from the finished report: what the model proposed in its first reply and in the repair call, what
it had been given, what our code did with each proposal, and whether today's Risk Analyst would still say the same.

A saved report copies each risk's title and summary word for word, so they name the raw replies it was made from. The
text the model was given is built again from the stored filing by running today's Risk Analyst on those replies. It is
the same text only if the request is the same to the last character, which the kept replies prove (they are stored by
request). When only a setting of the call was changed since, the kept reply still answers the same call with the earlier
setting; both are told apart. Whatever cannot be proven is "unknown", never guessed. No model is called: a request
without a kept reply is refused.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from unittest.mock import patch

from openai import APIStatusError

from app.agents.shared.llm_call import complete_once
from app.agents.shared.quotes import match_quote
from app.agents.specialized.risk_analyst import RiskAnalystAgent, RiskAuditOutput, RiskItem, agent_risk_analyst
from app.agents.specialized.risk_analyst.modules.risk_inventory import InventoryResult, read_risk_proposals
from evals.grounding.gateway import NOT_PAID, KeptPosts
from evals.grounding.replies import REPLIES, Reply, replies_naming
from evals.risks.labels import FilingLabels, RiskLabel
from evals.risks.matches import Matches, RiskText, unmatched

NOT_GIVEN = "(a) the proof was not in the text the model was given"
NOT_PROPOSED = "(b) the model was given the proof but did not propose the risk"
REMOVED = "(c) the model proposed it, and our code"
UNKNOWN = "unknown"
INCOMPLETE = "not every reply behind this report was kept or could be recognised"

REPAIR_NOTE = "Coverage repair pass"  # how the report's own notes on that call begin, whatever came of it
SAME, SETTING, OTHER = "same request", "same request with another setting", "another request"


@dataclass(frozen=True)
class Replies:
    """The raw replies behind a report."""

    judge: Optional[Reply]
    repair: Optional[Reply]  # None: no such call, or its reply was not found; `complete` tells the two apart
    complete: bool  # every reply behind the report is here
    malformed: int = 0  # proposals without a title or a summary, which the Risk Analyst discards

    def proposals(self) -> List[RiskText]:
        return [text for reply in (self.judge, self.repair) if reply is not None for text in proposed_risks(reply)]


@dataclass(frozen=True)
class Request:
    """Today's call, held against the kept reply."""

    prompt: str
    likeness: Optional[str]  # SAME, SETTING or OTHER; None: not known
    setting: str = ""  # what the kept call was sent with, when only that differs


@dataclass(frozen=True)
class Replay:
    """Today's Risk Analyst on the kept replies."""

    audit: RiskAuditOutput
    judge: Request
    repair: Optional[Request]  # None: today's code asks for no repair
    removed: Dict[RiskText, str]  # what today's code did with each proposal that is not in its result


def risk_texts(audit: RiskAuditOutput) -> List[RiskText]:
    return [(risk.risk_title, risk.risk_summary) for risk in audit.identified_risks]


def proposed_risks(reply: Reply) -> List[RiskText]:
    """The risks in a raw reply, read as the Risk Analyst reads them."""
    return [(risk.risk_title, risk.risk_summary) for risk in read_risk_proposals(dict(reply.answer)).risks]


def kept_replies(audit: RiskAuditOutput, folder: Path = REPLIES) -> Replies:
    """The replies this report was made from. A reply counts as found only when it is the one that shares a risk with the
    report; the set is complete when these replies hold every reported risk and as many proposals as the report counts, and
    the report tells of no repair call whose reply is not among them."""
    held = set(risk_texts(audit))
    found: Dict[bool, Dict[str, Reply]] = {True: {}, False: {}}
    for reply in replies_naming("identified_risks", folder):
        if held & set(proposed_risks(reply)):
            found["primary_threat_risk_id" in reply.answer][reply.text] = reply
    judge, repair = (next(iter(f.values())) if len(f) == 1 else None for f in (found[True], found[False]))
    replies = Replies(judge, repair, complete=False, malformed=sum(
        read_risk_proposals(dict(reply.answer)).malformed for reply in (judge, repair) if reply is not None))
    repair_told = any(note.startswith(REPAIR_NOTE) for note in audit.data_quality.notes)
    counted = sum(len(reply.answer["identified_risks"]) for reply in (judge, repair)
                  if reply is not None and isinstance(reply.answer["identified_risks"], list))
    return replace(replies, complete=judge is not None and held <= set(replies.proposals())
                   and counted == audit.data_quality.risks_proposed and (repair is not None or not repair_told))


class _Answered(RiskAnalystAgent):
    """Takes the kept replies as the model's answers, and notes whether today's requests would have got those same ones."""

    def __init__(self, replies: Replies):
        super().__init__()
        self.replies = replies
        self.judge: Optional[Request] = None
        self.repair: Optional[Request] = None

    def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        self.judge = self._compare(prompt, self.replies.judge, super()._run_judgement_llm, self.get_system_prompt())
        return self.replies.judge.text

    def _run_repair_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        self.repair = self._compare(prompt, self.replies.repair, super()._run_repair_llm, None)
        if self.replies.repair is None:
            raise LookupError("no kept reply")  # the agent goes on without a repair
        return self.replies.repair.text

    def _compare(self, prompt: str, kept: Optional[Reply], today: Callable[..., str], system_prompt: Optional[str]) -> Request:
        if kept is None:
            return Request(prompt, None)
        answers = [_answers(lambda: today(prompt, None), kept)]
        if answers[0]:
            return Request(prompt, SAME)
        for json_mode in (True, False):  # how these calls were sent before they had a length limit
            answers.append(_answers(lambda: complete_once(
                self.model_name, prompt, system_prompt=system_prompt, max_retries=0, json_mode=json_mode), kept))
            if answers[-1]:
                return Request(prompt, SETTING, f"no length limit, {'JSON mode' if json_mode else 'plain text'}")
        return Request(prompt, None if None in answers else OTHER)


def _answers(ask: Callable[[], str], kept: Reply) -> Optional[bool]:
    """Whether the kept reply is the one this call gets; None when the call says nothing about it."""
    try:
        return ask() == kept.text
    except APIStatusError as e:
        return False if e.status_code == NOT_PAID else None  # refused: no kept reply answers this request
    except Exception:  # anything else says nothing about the request
        return None


def replay(ticker: str, fiscal_year: int, available_years: Sequence[int], replies: Replies) -> Replay:
    """Needs the stored filing and the first reply: without them today's Risk Analyst sends another request, which would
    look like a change in it."""
    agent = _Answered(replies)
    verify = agent_risk_analyst.verify_inventory
    last: List[Tuple[List[RiskItem], InventoryResult]] = []

    def watched(risks: List[RiskItem], pool: Any) -> InventoryResult:
        result = verify(risks, pool)
        last.append((risks, result))
        return result

    with KeptPosts(pay=False).installed(), patch.object(agent_risk_analyst, "verify_inventory", watched):
        audit = agent.analyze(ticker, fiscal_year, available_fiscal_years=list(available_years))
    removed = _removed(*last[-1], held=risk_texts(audit)) if last else {}
    return Replay(audit, agent.judge or Request("", None), agent.repair, removed)


def _removed(risks: Sequence[RiskItem], result: InventoryResult, held: Sequence[RiskText]) -> Dict[RiskText, str]:
    survived = {id(risk) for risk in result.survivors}
    told = {}
    for risk in risks:
        text = (risk.risk_title, risk.risk_summary)
        if text in held:
            continue
        if id(risk) in result.absorbed:
            told[text] = f"merged it into '{result.absorbed[id(risk)].risk_title}'"
        elif id(risk) in survived:
            told[text] = "cut it at the limit on the number of risks"
        else:
            told[text] = "dropped it, because none of its quotes is in the text they were checked against"
    return told


def same_result(audit: RiskAuditOutput, played: Replay) -> bool:
    return (risk_texts(audit), audit.primary_threat_risk_id) == (risk_texts(played.audit), played.audit.primary_threat_risk_id)


def what_our_code_did(text: RiskText, audit: RiskAuditOutput, played: Optional[Replay]) -> str:
    """What happened to a proposal that is not in the report; today's code proves it only when it gives the same report."""
    if played is None or not same_result(audit, played) or text not in played.removed:
        return "removed it, how is unknown"
    return played.removed[text]


def _given(replay: Replay) -> Optional[str]:
    """All the text the model was given; None when it is not proven to be the same."""
    requests = [request for request in (replay.judge, replay.repair) if request is not None]
    proven = all(request.likeness in (SAME, SETTING) for request in requests)
    return "\n".join(request.prompt for request in requests) if proven else None


def where_lost(label: RiskLabel, audit: RiskAuditOutput, matches: Matches, replies: Replies, played: Optional[Replay]) -> str:
    """Why a top risk is missing from the report."""
    lost = [text for text in dict.fromkeys(replies.proposals()) if text not in risk_texts(audit)]
    proposed = [text for text in lost if text in matches and matches[text].label == label.name]
    if proposed:
        return "; ".join(f"{REMOVED} {what_our_code_did(text, audit, played)} ('{text[0]}')" for text in proposed)
    if not replies.complete:
        return f"{UNKNOWN}: {INCOMPLETE}"
    if replies.malformed:
        return f"{UNKNOWN}: {replies.malformed} proposal(s) had no title or no summary, and our code dropped them"
    open_matches = unmatched(lost, matches)
    if open_matches:
        return f"{UNKNOWN}: '{open_matches[0][0]}' was proposed and is not matched yet"
    unsure = [text[0] for text in dict.fromkeys(replies.proposals()) if text in matches and label.name in matches[text].could_be]
    if unsure:
        return (f"{UNKNOWN}: the unsure match of '{unsure[0]}' could be this risk; if it is not: "
                f"{_not_proposed(label, played)}")
    return _not_proposed(label, played)


def _not_proposed(label: RiskLabel, played: Optional[Replay]) -> str:
    """Whether the model had been given the proof of a risk that it did not propose."""
    prompts = _given(played) if played is not None else None
    if prompts is None:
        return f"{UNKNOWN}: not proposed, and the text the model was given cannot be rebuilt"
    proof = [quote for quote in label.quotes if quote.decisive]
    given = sum(match_quote(quote.quote, prompts, allow_fuzzy=False) is not None for quote in proof)
    if not given:
        return f"{NOT_GIVEN}: it stands in {', '.join(dict.fromkeys(quote.item for quote in proof))}"
    return NOT_PROPOSED + (f" ({given} of its {len(proof)} deciding quotes)" if given < len(proof) else "")


def freshness(filing: FilingLabels, audit: RiskAuditOutput, replies: Replies, played: Optional[Replay]) -> str:
    """Whether the saved report still shows what today's Risk Analyst does with this filing."""
    if played is None or not replies.complete:
        return "unknown whether its risks are out of date"
    requests = {"first call": played.judge, "repair call": played.repair}
    if (played.repair is None) != (replies.repair is None):
        return f"OUT OF DATE, today's code {'no longer makes' if played.repair is None else 'now makes'} a repair call"
    changed = [name for name, r in requests.items() if r is not None and r.likeness == OTHER]
    if changed:
        return (f"OUT OF DATE, today's Risk Analyst sends another request in the {' and the '.join(changed)} "
                "(prompt, filing text, model, or a setting that cannot be told apart)")
    if any(r is not None and r.likeness is None for r in requests.values()):
        return "unknown whether its risks are out of date"
    if not same_result(audit, played):
        return f"OUT OF DATE, today's checks make another list of the same replies: {_names(played.audit)}"
    setting = [f"{name}: {r.setting}" for name, r in requests.items() if r is not None and r.likeness == SETTING]
    result = "today's checks make the same list of the same replies"
    if setting:
        return (f"SETTING CHANGED SINCE, and only that: prompts, filing text and model are the same, and {result}. The saved "
                f"calls had other settings ({'; '.join(setting)}); what the model replies with today's is not known")
    return f"its risks are up to date: the requests are the same and {result}"


def _names(audit: RiskAuditOutput) -> str:
    return ", ".join(f"'{title}'" for title, _ in risk_texts(audit)) or "no risk"
