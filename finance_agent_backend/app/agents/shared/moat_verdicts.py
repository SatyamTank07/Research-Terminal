"""Removes a writer's verdict on the company's moat when the check behind it found nothing either way.

A sentence that rates the moat, a competitive advantage or the competitive position, or claims a mechanism of one (network
effects, switching costs), has nothing behind it then, whether it praises or criticises; code states the status instead.
Who the company competes with, an advantage given to rivals and a quoted filing phrase are facts and stay. A fact and a
verdict in one sentence are parted only at a clear clause boundary, and only when a full sentence is left.

This reads words, not meaning: a verdict in unusual words ("hard for anyone to copy") gets through.
"""

import re
from typing import List, NamedTuple, Sequence

from app.agents.shared.facts import SLOT, drop_connector, quote_matches, split_sentences

_STRENGTH = (r"(?:strong|weak|solid|robust|fragile|durable|dominant|commanding|entrenched|defensible|unassailable|vulnerable|"
             r"unproven|advantaged|superior|inferior)(?:er|est)?")
_RIVAL = (r"(?:rival|competitor|peer|incumbent|entrant|challenger|"
          r"(?:larger|bigger|smaller|other|global|established|newer) (?:[\w-]+ )?(?:compan(?:y|ie)|firm|player|bank|retailer|"
          r"vendor|provider|manufacturer|producer|insurer|operator)s?)")
# A named mechanism, or an advantage or position the company is said to have, to lack or to need.
_VERDICT = re.compile(
    r"\bmoats?\b"
    r"|\bnetwork[- ]effects?\b|\bswitching[- ](?:costs?|barriers?)\b|\bcost leadership\b|\befficient scale\b"
    r"|\b(?:barriers? to entry|entry barriers?)\b|\b(?:customer|vendor|user|ecosystem|platform)[- ](?:lock[- ]?in|stickiness)\b"
    r"|\bcompetitive(?:[ -][\w-]+)? (?:(?:dis)?advantages?|edge|position(?:s|ing)?|strengths?|superiority|differentiation|"
    r"barriers?|durability|resilience|standing|footing)\b"
    r"|\bcompetitively (?:[\w-]+ )?(?:positioned|(?:dis)?advantaged)\b"
    r"|\b(?:cost|scale|brand|structural|sustainable|durable|lasting|enduring|distinct|technolog(?:y|ical)|incumbency|"
    r"first[- ]mover)(?:[- ][\w-]+)? (?:(?:dis)?advantages?|edge)\b"
    rf"|\b(?:advantages?|edge) (?:over|against|relative to) (?:[\w-]+ ){{0,3}}?{_RIVAL}s?\b"
    rf"|\b{_STRENGTH} (?:[\w-]+ )?(?:market|industry|strategic) position(?:s|ing)?\b"
    rf"|\b(?:market|industry|strategic) position(?:ing)? (?:is|are|remains?|looks?|appears?|seems?) (?:[\w-]+ ){{0,2}}?{_STRENGTH}\b"
    rf"|\bposition(?:ed|ing)? (?:against|relative to|versus) (?:[\w-]+ ){{0,3}}?{_RIVAL}s?\b",
    re.IGNORECASE,
)
# "Could weaken its competitive position": a risk to the position, not a rating of it.
_POSITION_AT_RISK = re.compile(
    r"\b(?:could|may|might|would|can) (?:[\w-]+ ){0,3}?(?:harm|hurt|weaken|erode|impair|damage|affect|impact|reduce|undermine|"
    r"threaten|pressure)(?: [\w'’-]+){0,3}? competitive position(?:s|ing)?\b",
    re.IGNORECASE,
)

# Rivals hold the advantage: its owner, the subject of a verb that agrees with them, or the ones it is handed to.
_NO_COMPANY = r"(?:(?!\b(?:the company|its?|but|no|not|without|lacks?|few|little)\b)[^;.])"
_HOLD_PLURAL = r"\b(?:have|hold|enjoy|possess|wield|retain|command|benefit from)\b"
_HOLD_SINGULAR = r"\b(?:has|holds|enjoys|possesses|wields|retains|commands|benefits from)\b"
_RIVALS_HOLD = re.compile(
    rf"\b{_RIVAL}(?:s['’]|['’]s) (?:[\w-]+ ){{0,3}}$"
    rf"|\b{_RIVAL}s?\b(?P<link>,? (?:that|who|which|with|whose|enjoying|holding|having)\b)?{_NO_COMPANY}{{0,80}}$"
    rf"|\b(?:gives?|giving|leaves?|leaving|hands?|handing|offers?|offering) (?:[\w-]+ ){{0,3}}?{_RIVAL}s? (?!no |little )(?:[\w-]+ ){{0,3}}$",
    re.IGNORECASE,
)
_HELD_BY_RIVALS = re.compile(rf"^ (?:(?:held|enjoyed|possessed) by|of) (?:[\w-]+ ){{0,3}}?{_RIVAL}s?\b", re.IGNORECASE)
_COMPARED = re.compile(r"\b(?:unlike|over|against|than|versus|to|from|among|beyond|with) (?:[\w-]+ ){0,3}$", re.IGNORECASE)

_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”")
_LINE_START = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)(\*\*[^*]+\*\*:?\s*)?")
_BOUNDARY = re.compile(r"\s*;\s*|,?\s+(?P<main>but|while)\s+|,\s+(?P<sub>indicating|suggesting|which)\s+", re.IGNORECASE)
_NOT_A_BOUNDARY = re.compile(r"\bnot (?:only|just|merely|simply)\b|\b(?:nothing|anything|all|none) but\b", re.IGNORECASE)
_SOFT = re.compile(r"(?:suggest|indicat|signal|reflect|impl(?:y|ies)|underscor|highlight|point)", re.IGNORECASE)
_VERB = (r"(?:is|are|was|were|has|have|had|can|could|will|would|may|might|does|do|did|remains?|stands?|stood|grew|grows?|rose|"
         r"rises?|fell|falls?|sells?|sold|operates?|competes?|faces?|generates?|reports?|serves?|earns?|relies|rely|derives?|"
         r"offers?|provides?|holds?|held|maintains?|shows?|carr(?:y|ies)|makes?|made|runs?|ran|owns?|spends?|spent|trades?|"
         r"exceeds?|supports?|covers?|comes?|came|leaves?|left|gives?|gave|keeps?|kept|buys?|bought|builds?|built|depends?|"
         r"includes?|accounts?|continues?|requires?|exhibits?|benefits?|raises?|creates?|limits?|means?|poses?|underscores?|"
         r"suggests?|weighs?|reflects?|increases?|reduces?|uses?|plans?|expects?|believes?|delivers?|produces?|achieves?|yields?|"
         r"drives?|allows?|helps?|needs?|targets?|focuses|indicates?|appears?|seems?|looks?|brings?|adds?|pays?|paid|leads?|led|"
         r"lies|rests?|sits?|sets?|begins?|began|becomes?|became|takes?|took|gets?|got|goes|went|sees?|saw|\w{2,}ed)")
_FULL = re.compile(rf"^(?!{_VERB}\b)(?:(?!\b(?:that|which|who)\b).)*?[\w'’)}}_-]+ (?:\w+ly )?{_VERB}\b", re.IGNORECASE)
_DEPENDENT = re.compile(r"^(?:although|though|even though|while|whereas|if|because|since|as|when|despite|given|unless|with)\b[^,]*$",
                        re.IGNORECASE)
_HANGING = re.compile(r"\b(?:and|or|of|to|the|a|an|with|by|for|in|on|as|that|which|is|are|was|were|has|have)$", re.IGNORECASE)
# How a clause may open when it has to stand alone; anything else could be the second half of a shared subject.
_OWN_SUBJECT = re.compile(r"^(?:the|its?|their|they|a|an|each|every|most|many|some|free|revenues?|sales|net|gross|operating|cash|"
                          r"margins?|management|demand|earnings|growth|debt|customers?|competition|competitors?|rivals?)\b", re.IGNORECASE)
_LEANS_BACK = re.compile(rf"^(?:This|That|These|Such)\s+(?:a )?(?:{_VERB}|lack|absence|uncertainty|gap|weakness|strength|position|"
                         r"advantage|ambiguity)\b")


class MoatScreen(NamedTuple):
    text: str
    removed: int  # sentences that are gone
    shortened: int  # sentences that lost a clause


class _Clause(NamedTuple):
    lead: str  # the punctuation and connecting word before it
    word: str  # that word: "but", "while", "which", ...; ";"; "" for the first clause
    text: str
    verdict: bool


def without_moat_verdicts(text: str, quotes: Sequence[str] = ()) -> MoatScreen:
    """The text without its verdicts on the company's moat. `quotes` are the verified filing quotes: a phrase copied from one
    is the filing's own. Bullets and bold labels are kept, a label that names the moat goes."""
    lines: List[str] = []
    removed = shortened = 0
    for line in text.split("\n"):
        start = _LINE_START.match(line)
        prefix, label = start.group(1), start.group(2) or ""
        kept: List[str] = []
        after_removed = False
        sentences = [s for s in split_sentences(line[start.end():]) if s.strip()]
        for sentence in sentences:
            left = "" if after_removed and _LEANS_BACK.match(sentence) else cut_verdict(sentence, quotes)
            if not left:
                removed += 1
                after_removed = True
                continue
            shortened += left != sentence
            kept.append(drop_connector(left) if after_removed else left)
            after_removed = False
        if kept:
            lines.append(prefix + ("" if _VERDICT.search(label) else label) + " ".join(kept))
        elif not sentences:
            lines.append(line)
    return MoatScreen(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip(), removed, shortened)


def cut_verdict(sentence: str, quotes: Sequence[str] = ()) -> str:
    """The sentence as it is when it holds no verdict, else what is left of it as a full sentence, else ""."""
    clauses = _clauses(sentence, quotes)
    if not any(clause.verdict for clause in clauses):
        return sentence
    kept: List[_Clause] = []
    parent_kept = True
    for clause in clauses:
        if clause.word in ("which", "indicating", "suggesting"):  # hangs on the clause before it
            soft = clause.word != "which" or _SOFT.match(clause.text)
            if parent_kept and not clause.verdict and not soft:
                kept.append(clause)
            continue
        stands_alone = parent_kept or (clause.word in (";", "but") and _stands_alone(clause.text))
        parent_kept = not clause.verdict and stands_alone
        if parent_kept:
            kept.append(clause)
    if not kept:
        return ""
    # ", which ..." can stand inside a clause ("The company, which has no moat, grew"), so what is before it may lack its verb.
    nested = any(clause.word in ("which", "indicating", "suggesting") for clause in clauses)
    opens = kept[0].text
    if not (_reads_whole(opens) if nested or kept[0] is not clauses[0] else len(opens.split()) >= 2 and not _DEPENDENT.match(opens)):
        return ""
    left = kept[0].text + "".join(clause.lead + clause.text for clause in kept[1:])
    if kept[-1] is not clauses[-1]:
        left = left.rstrip(" ,;:.") + "."
    if kept[0] is not clauses[0]:
        left = drop_connector(left)
        left = left[0].upper() + left[1:]
    balanced = left.count("(") == left.count(")") and left.count("**") % 2 == 0
    return left if balanced and not _HANGING.search(left.rstrip(".")) else ""


def _clauses(sentence: str, quotes: Sequence[str]) -> List[_Clause]:
    def blank(match: re.Match) -> str:
        return "_" * len(match.group(0))

    def blank_filing_words(match: re.Match) -> str:
        return blank(match) if quote_matches(match.group(1) or match.group(2), quotes) else match.group(0)

    shape = SLOT.sub(blank, _QUOTED.sub(blank, sentence))  # same length: no boundary inside a quotation or a slot
    seen = SLOT.sub(blank, _QUOTED.sub(blank_filing_words, sentence))
    cuts = [] if _NOT_A_BOUNDARY.search(shape) else list(_BOUNDARY.finditer(shape))
    starts, ends = [0, *(m.end() for m in cuts)], [*(m.start() for m in cuts), len(sentence)]
    leads = ["", *(sentence[m.start():m.end()] for m in cuts)]
    words = ["", *((m.group("main") or m.group("sub") or ";").lower() for m in cuts)]
    return [_Clause(lead, word, sentence[a:b], _is_verdict(seen[a:b])) for lead, word, a, b in zip(leads, words, starts, ends)]


def _is_verdict(clause: str) -> bool:
    clause = _POSITION_AT_RISK.sub(" ", clause)
    return any(not _is_the_rivals(clause, match) for match in _VERDICT.finditer(clause))


def _is_the_rivals(clause: str, verdict: re.Match) -> bool:
    before = clause[:verdict.start()]
    if _HELD_BY_RIVALS.match(clause[verdict.end():]):
        return True
    owner = _RIVALS_HOLD.search(before)
    if owner is None:
        return False
    holder = re.match(rf"{_RIVAL}(s?)\b", owner.group(0), re.IGNORECASE)
    if holder is None or re.match(r"['’]", owner.group(0)[holder.end():]):  # handed to them, or their own by an apostrophe
        return True
    if owner.group("link"):
        return True
    rest = owner.group(0)[holder.end():]
    plural = holder.group(0).lower().endswith("s")
    return bool(re.search(_HOLD_PLURAL if plural else _HOLD_SINGULAR, rest, re.IGNORECASE)) and not _COMPARED.search(before[:owner.start()])


def _stands_alone(text: str) -> bool:
    text = drop_connector(text[0].upper() + text[1:]) if text else ""
    if _LEANS_BACK.match(text):
        return False
    return bool(_OWN_SUBJECT.match(text) or re.match(r"[A-Z{_]", text) and not re.match(rf"(?i:{_VERB})\b", text)) and _reads_whole(text)


def _reads_whole(text: str) -> bool:
    return bool(_FULL.search(SLOT.sub("_", text))) and not _DEPENDENT.match(text)


__all__ = ["MoatScreen", "cut_verdict", "without_moat_verdicts"]
