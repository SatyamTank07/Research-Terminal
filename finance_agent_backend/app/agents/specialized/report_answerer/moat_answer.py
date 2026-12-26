"""How a chat answer speaks of a moat that was not verified: in code's words, never the model's.

The Strategist's output says what its check found (`moat_wording.chat`). It is offered as one slot, and a sentence that
only passes it on becomes the same ready-made sentence every time. While the moat is open (not confirmed, not assessed),
a verdict the model types itself is replaced by that sentence, so a question about the moat still gets its answer.
"""

import re
from typing import List, Optional, Sequence

from app.agents.shared.facts import SLOT, split_sentences
from app.agents.shared.moat_verdicts import cut_verdict
from app.agents.specialized.business_strategist import BusinessMoatOutput

MOAT_STATUS = "moat_status"
READY_MADE = f"The report says that {{{MOAT_STATUS}}}."
_LINE_PREFIX = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)")


def has_status(moat: Optional[BusinessMoatOutput]) -> bool:
    """The moat was not verified, so the answer states the status instead of a rating."""
    return moat is not None and moat.moat_assessment != "verified"


def is_about_a_moat(text: str) -> bool:
    return cut_verdict(text) != text


def state_moat_status(text: str, moat: Optional[BusinessMoatOutput], quotes: Sequence[str]) -> str:
    """The answer with the ready-made sentence, once, for each sentence that only states the status or that types a verdict
    on an open moat. What else such a sentence says stays when it can stand alone."""
    if not has_status(moat):
        return text
    lines: List[str] = []
    said = False
    for line in text.split("\n"):
        prefix = _LINE_PREFIX.match(line).group(1)
        kept: List[str] = []
        for sentence in split_sentences(line[len(prefix):]):
            left = cut_verdict(sentence, quotes) if moat.moat_is_open else sentence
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


__all__ = ["MOAT_STATUS", "READY_MADE", "has_status", "is_about_a_moat", "state_moat_status"]
