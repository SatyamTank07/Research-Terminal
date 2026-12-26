"""What the moat check found, in words, one set for every reader.

"Not confirmed" (a moat was proposed, but no quote passed our check), "not assessed" (no moat judgement was made) and
"no moat found" (the analysis looked and found none) mean different things. Only the last is a finding about the
company, and none of them is the filing's fault: a filing need not prove a moat, and our check can miss one.

The words are a field of the Strategist's output (`BusinessMoatOutput.moat_wording`); other agents read them there.
"""

import re
from typing import Sequence, Tuple

from pydantic import BaseModel, Field

NO_MOAT_RATIONALE = "Our analysis of the filing found no structural competitive advantage."
NOT_CONFIRMED_RATIONALE = "Not confirmed: no quote given for the proposed moat passed our check."
NOT_ASSESSED_PREFIX = "Not assessed: "

_SOURCE = r"(?:filing|10-K|annual report|document|disclosures?|Item 1)"
_BLAMES_THE_FILING = re.compile(
    rf"\b{_SOURCE}\s+(?:\w+ly\s+)?(?:(?:does|do|did|could|can)(?: not|n[’']t)|cannot|fails? to|failed to|lacks?|lacked|is silent"
    r"|(?:offer|provide|evidence|contain|give|show|present|include|disclose|describe|have|has)s?d? (?:no|little|insufficient)\b)"
    r"|(?:\b(?:no|not|without|lack of|absence of|insufficient|little)\b|n[’']t\b)[^.;]{0,60}"
    r"\b(?:support|evidence|disclos|describ|mention|document|indicat|provid|identif|prove)\w*[^.;]{0,30}"
    rf"\b(?:in|by|from|within) (?:the|its|this)(?: [\w'-]+)? {_SOURCE}\b",
    re.IGNORECASE,
)


class MoatWording(BaseModel):
    """The moat status for a report (`sentence`), a table cell or header (`label`) and a chat answer (`chat`)."""

    sentence: str = Field(..., description="Full sentences for the report; empty for a verified moat, whose prose the writer writes")
    label: str = Field(..., description="Short label for a table cell, a header or a status line")
    chat: str = Field(..., description="Clause that completes 'The report says that ...'; for a verified moat, what backs the rating")


def blames_the_filing(text: str) -> bool:
    """The text says that the filing fails to show something, which nothing here can know."""
    return bool(_BLAMES_THE_FILING.search(text or ""))


def moat_wording(status: str, moat_type: str, rationale: str, segment_moats: Sequence[Tuple[str, str]]) -> MoatWording:
    """The words for one of the four `moat_assessment` values. `segment_moats` are the verified (segment, type) pairs:
    a segment may have a proven moat while the company as a whole has none that we could confirm."""
    if status == "verified":
        return MoatWording(sentence="", label=moat_type, chat="backed by verified filing quotes")
    moat = "company-wide moat" if segment_moats else "moat"
    reason = rationale.strip()
    if status == "no_moat":
        said = f"Our analysis of the filing found no {moat}."
        if reason and reason != NO_MOAT_RATIONALE and not blames_the_filing(reason):
            said += f" {reason if reason[-1] in '.!?' else reason + '.'}"
        label, chat = "No moat found", f"the analysis found no {moat}"
    elif status == "unsupported":
        said = (f"We could not confirm a {moat}: one was proposed, but no quote passed our check. "
                "This does not mean the company has none.")
        label, chat = "Not confirmed", f"a {moat} could not be confirmed, which does not mean there is none"
    else:
        why = reason.removeprefix(NOT_ASSESSED_PREFIX).rstrip(".") if reason.startswith(NOT_ASSESSED_PREFIX) else ""
        said = f"The {moat} was not assessed{': ' + why if why else ''}."
        label, chat = "Not assessed", f"the {moat} was not assessed"
    if segment_moats:
        listed = " and ".join(f"{name} ({kind})" for name, kind in segment_moats)
        found = f"{'one segment has' if len(segment_moats) == 1 else 'some segments have'} a confirmed moat: {listed}"
        said += f" {found[0].upper()}{found[1:]}."
        chat += f"; {found}"
    return MoatWording(sentence=said, label=label, chat=chat)


__all__ = ["MoatWording", "NO_MOAT_RATIONALE", "NOT_ASSESSED_PREFIX", "NOT_CONFIRMED_RATIONALE", "blames_the_filing",
           "moat_wording"]
