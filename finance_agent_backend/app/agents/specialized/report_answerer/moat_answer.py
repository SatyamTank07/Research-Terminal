"""How a chat answer speaks of a moat that was not verified: in code's words, never the model's.

The Strategist's output says what its check found (`moat_wording.chat`). It is offered as one slot, and a sentence that
only passes it on becomes the same ready-made sentence every time. It also replaces a verdict the model types itself: any
verdict while the moat is open (not confirmed, not assessed), and after a finding of "no moat" one that contradicts the
finding or blames the filing for it.
"""

import re
from typing import List, Optional, Sequence

from app.agents.shared.facts import SLOT, split_sentences
from app.agents.shared.moat_verdicts import cut_verdict
from app.agents.specialized.business_strategist import BusinessMoatOutput

MOAT_STATUS = "moat_status"
READY_MADE = f"The report says that {{{MOAT_STATUS}}}."
_ASKS_FOR_AN_EDGE = re.compile(r"\b(?:edge(?! computing)|(?<!tax )(?<!take )advantages?)\b", re.IGNORECASE)
_DENIES = re.compile(r"\b(?:no|not|none|never|lacks?|lacking|without|absence)\b|n['’]t\b", re.IGNORECASE)
_NAMES_THE_FILING = re.compile(r"\b(?:filing|10-K|annual report)\b", re.IGNORECASE)
_LINE_PREFIX = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)")


def has_status(moat: Optional[BusinessMoatOutput]) -> bool:
    """The moat was not verified, so the answer states the status instead of a rating."""
    return moat is not None and moat.moat_assessment != "verified"


def is_about_a_moat(text: str) -> bool:
    return cut_verdict(text) != text


def asks_about_a_moat(question: str) -> bool:
    return is_about_a_moat(question) or bool(_ASKS_FOR_AN_EDGE.search(question))


def without_the_moat(missing: str) -> str:
    """The rest of a "what is missing" phrase: the status of the moat is in the report, whatever the model says."""
    if not is_about_a_moat(missing):
        return missing
    return " and ".join(part for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", missing) if part and not is_about_a_moat(part))


def _screened(sentence: str, moat: BusinessMoatOutput, quotes: Sequence[str]) -> str:
    left = cut_verdict(sentence, quotes)
    if left == sentence or moat.moat_is_open:
        return left
    return sentence if _DENIES.search(sentence) and not _NAMES_THE_FILING.search(sentence) else left


def state_moat_status(text: str, moat: Optional[BusinessMoatOutput], quotes: Sequence[str]) -> str:
    """The answer with the ready-made sentence, once, for each sentence that only states the status or that types a verdict
    of its own. What else such a sentence says stays when it can stand alone."""
    if not has_status(moat):
        return text
    lines: List[str] = []
    said = False
    for line in text.split("\n"):
        prefix = _LINE_PREFIX.match(line).group(1)
        kept: List[str] = []
        for sentence in split_sentences(line[len(prefix):]):
            left = _screened(sentence, moat, quotes)
            slots = {fact_id for _, fact_id, _ in SLOT.findall(left)}
            if slots == {MOAT_STATUS}:
                left = ""
            if left:
                kept.append(left)
            if left != sentence and not said:
                kept.append(READY_MADE)
                said = True
        if kept or not line.strip():
            lines.append(prefix + " ".join(kept) if kept else line)
    return "\n".join(lines).strip()


__all__ = ["MOAT_STATUS", "READY_MADE", "asks_about_a_moat", "has_status", "state_moat_status", "without_the_moat"]
