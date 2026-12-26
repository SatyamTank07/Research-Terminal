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
# An advantage the company would have, not a product or a benefit: "Medicare Advantage", "leading-edge chips", "tax advantages".
_ASKS_FOR_AN_EDGE = re.compile(
    r"(?:\b[Ii]ts|\b[Tt]heir|['’]s|\b(?:have|has)(?: an?| any)?) (?:(?!tax\b)\w+ )?(?:edge|advantages?)"
    r"(?=[?.,!]|$| (?:over|against|in|and|or)\b)"
    r"|\b(?:edge|advantages?) (?:over|against)\b|\badvantages? (?:does|do)\b"
    r"|\bcompetitive (?:position|advantage|edge)|\b[Hh]ow (?:strong|weak|durable|defensible)\b.*\bposition\b")
_SOURCE = r"(?:filing|10-K|annual report|disclosures?|document)"
_BLAMES_THE_FILING = re.compile(
    rf"\b{_SOURCE}\b[^.;,]{{0,30}}(?:\b(?:not|no|cannot|lacks?|fails?|little)\b|n['’]t\b)"
    rf"|\b(?:not|no|never|without|lack)\b[^.;,]{{0,60}}\b(?:by|in|from) (?:the|its|this) {_SOURCE}\b", re.IGNORECASE)
_TERM = (r"(?:moats?|(?:competitive|cost|scale|brand)(?: \w+)? (?:advantages?|edge)|network effects?|switching costs?|barriers to entry|"
         r"competitive position)\b")
_WEAK = r"(?:no|not|little|few|limited|weak|low|fragile|falling|eroding)\b"
# The company is said to have one, against the finding; "no doubt it has" is no denial, "does not have" is.
_CLAIMS_ONE = re.compile(
    rf"(?:has|have|had|enjoys?|holds?|possess(?:es)?|benefits? from|finds?|found|built|maintains?|there (?:is|are)) "
    rf"(?:(?!{_WEAK})[\w-]+,? ){{0,4}}?{_TERM}"
    rf"|(?:strong|high|wide|durable|powerful|significant|sustainable|clear) (?:(?!{_WEAK})[\w-]+ )?{_TERM}", re.IGNORECASE)
_DENIED = re.compile(r"(?:\b(?:no|not|never|without|lacks?|lacking|(?:lack|absence) of|cannot)|n['’]t)"
                     r"(?: [\w-]+)?(?: an?)? $", re.IGNORECASE)
_ATTRIBUTE = re.compile(r"^(?:(?:its|their|the) .*|"
                        r"(?:type|durability|trajectory|sources?|strength|evidence|width|rating)s?)$", re.IGNORECASE)
_LINE_PREFIX = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)")


def has_status(moat: Optional[BusinessMoatOutput]) -> bool:
    """The moat was not verified, so the answer states the status instead of a rating."""
    return moat is not None and moat.moat_assessment != "verified"


def asks_about_a_moat(question: str) -> bool:
    return cut_verdict(question) != question or bool(_ASKS_FOR_AN_EDGE.search(question)) and "risk" not in question.lower()


def is_only_the_status(answer: str) -> bool:
    return _LINE_PREFIX.sub("", answer, count=1) == READY_MADE


def without_the_moat(missing: str) -> str:
    """The rest of a "what is missing" phrase: the status of the moat is in the report, whatever the model says."""
    if cut_verdict(missing) == missing:
        return missing
    left: List[str] = []
    after_the_moat = False
    for part in re.split(r",\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", missing):
        if cut_verdict(part) != part:
            after_the_moat = True
        elif part and not (after_the_moat and _ATTRIBUTE.match(part)):
            left.append(part)
    return " and ".join(left)


def _screened(sentence: str, moat: BusinessMoatOutput, quotes: Sequence[str]) -> str:
    left = cut_verdict(sentence, quotes)
    if left == sentence or moat.moat_is_open:
        return left
    said = SLOT.sub(" ", sentence)
    claims_one = any(not _DENIED.search(said[:match.start()]) for match in _CLAIMS_ONE.finditer(said))
    return left if claims_one or _BLAMES_THE_FILING.search(said) else sentence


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


__all__ = ["MOAT_STATUS", "READY_MADE", "asks_about_a_moat", "has_status", "is_only_the_status", "state_moat_status",
           "without_the_moat"]
