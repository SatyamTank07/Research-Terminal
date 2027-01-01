"""Follows a moat back from the finished report: what the model replied, what it had been given, and whether today's
Strategist would still say the same.

A saved report holds only the final result. The raw reply is found by its business summary, which the report copies word
for word. The text the model was given is built again from the stored filing by running today's Strategist on that reply:
it is the same text only if the request is the same to the last character, which the kept replies prove (they are stored
by request). Whatever cannot be proven is "unknown", never guessed. No model is called: a request without a kept reply is
refused.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Mapping, Optional, Set

from openai import APIStatusError

from app.agents.shared.llm_call import parse_json_content
from app.agents.shared.quotes import match_quote
from app.agents.specialized.business_strategist import BusinessMoatOutput, BusinessStrategistAgent
from evals.grounding.gateway import NOT_PAID, KeptPosts
from evals.grounding.reports import CACHE_DIR
from evals.moats.labels import COMPANY, TYPES, FilingLabels, MoatLabel
from evals.moats.score import Moat, asked_about, proposed_moats, reported_moats

REPLIES = CACHE_DIR / "replies"
NOT_GIVEN = "(a) the proof was not in the text the model was given"
NOT_PROPOSED = "(b) the model was given the proof but did not propose the moat"
DROPPED = "(c) the model proposed it and our code dropped it"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Reply:
    text: str
    answer: Mapping[str, Any]


@dataclass(frozen=True)
class Replay:
    """Today's Strategist on the kept reply."""

    prompt: str
    same_request: Optional[bool]  # prompt, settings and model are those the kept reply answered; None: not known
    moat: BusinessMoatOutput


def kept_reply(moat: BusinessMoatOutput, folder: Path = REPLIES) -> Optional[Reply]:
    """The one kept reply this report was made from; None when there is none, or more than one that differs."""
    found = {}
    for path in sorted(folder.glob("*.json")):
        text = _content(path)
        answer = parse_json_content(text) if text and '"primary_moat"' in text else {}
        summary = answer.get("business_summary")
        if isinstance(summary, str) and summary.strip() and summary.strip() == moat.business_summary.strip():
            found[text] = Reply(text, answer)
    return next(iter(found.values())) if len(found) == 1 else None


def _content(path: Path) -> Optional[str]:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None  # an embedding, or another kind of call
    return content if isinstance(content, str) else None


class _Answered(BusinessStrategistAgent):
    """Takes the kept reply as the model's answer, and notes whether today's request would have got that same one."""

    def __init__(self, reply: str):
        super().__init__()
        self.reply, self.prompt = reply, ""
        self.same_request: Optional[bool] = None

    def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        self.prompt = prompt
        try:
            self.same_request = super()._run_judgement_llm(prompt, callbacks) == self.reply
        except APIStatusError as e:
            self.same_request = False if e.status_code == NOT_PAID else None  # refused: no kept reply answers this request
        except Exception:  # anything else says nothing about the request
            self.same_request = None
        return self.reply


def replay(ticker: str, fiscal_year: int, reply: Reply) -> Replay:
    """Needs the stored filing: without it the Strategist sends another request, which would look like a change in it."""
    agent = _Answered(reply.text)
    with KeptPosts(pay=False).installed():
        moat = agent.analyze(ticker, fiscal_year)
    return Replay(agent.prompt, agent.same_request, moat)


def where_lost(label: MoatLabel, filing: FilingLabels, moat: BusinessMoatOutput, reply: Optional[Reply],
               played: Optional[Replay]) -> str:
    """Why a supported moat is missing from the report."""
    if reply is None:
        return f"{UNKNOWN}: no kept reply belongs to this report"
    proposed = [claim.moat for claim in proposed_moats(reply.answer, filing, moat) if claim.scope == label.scope]
    if label.moat in proposed:
        return f"{DROPPED}{_notes(label.scope, label.moat, moat)}"
    unread = [kind for kind in proposed if kind not in TYPES]
    if unread:
        return f"{UNKNOWN}: the model proposed {unread[0]!r}, which is no moat type"
    if not asked_about(label.scope, filing, moat):
        return f"{UNKNOWN}: our code did not find this segment in the filing, so the model was never asked about it"
    if played is None or not played.same_request:
        return f"{UNKNOWN}: not proposed, and the text the model was given cannot be rebuilt"
    proof = [quote for quote in label.quotes if quote.decisive]
    given = [match_quote(quote.quote, played.prompt, allow_fuzzy=False) is not None for quote in proof]
    if all(given):
        return NOT_PROPOSED
    if not any(given):
        return f"{NOT_GIVEN}: it stands in {', '.join(dict.fromkeys(quote.item for quote in proof))}"
    absent = [quote.item for quote, seen in zip(proof, given) if not seen]
    return f"{UNKNOWN}: not proposed, and only part of the proof was given; missing from {', '.join(absent)}"


def _notes(scope: str, moat_type: str, moat: BusinessMoatOutput) -> str:
    """The report's own notes on the drop."""
    if scope == COMPANY:
        starts = tuple(f"{rank} moat '{moat_type}'" for rank in ("Primary", "Secondary"))
        notes = [note for note in moat.data_quality.notes if note.startswith(starts)]
    else:
        notes = [note for note in moat.data_quality.notes
                 if note.startswith(f"Segment moat for '{scope}'") and moat_type in note]
    return f": {' '.join(notes)}" if notes else ""


def freshness(filing: FilingLabels, moat: BusinessMoatOutput, played: Optional[Replay]) -> str:
    """Whether the saved report still shows what today's Strategist does with this filing."""
    if played is None or played.same_request is None:
        return "unknown whether its moats are out of date"
    if not played.same_request:
        return "OUT OF DATE, today's Strategist sends the model another request (prompt, filing text, settings or model)"
    saved, today = ({(c.scope, c.moat) for c in reported_moats(m, filing)} for m in (moat, played.moat))
    if saved != today:
        return f"OUT OF DATE, today's checks keep {_names(today)} of the same reply, the report holds {_names(saved)}"
    return "its moats are up to date, today's Strategist sends the same request and keeps the same moats of the reply"


def _names(moats: Set[Moat]) -> str:
    return ", ".join(f"{scope}: {kind}" for scope, kind in sorted(moats)) or "no moat"
