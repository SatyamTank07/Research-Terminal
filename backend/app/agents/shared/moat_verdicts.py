"""Removes a writer's verdict on the company's moat when the check behind it found nothing either way.

A sentence that rates the moat, a competitive advantage or the competitive position, or claims a mechanism of one (network
effects, switching costs), has nothing behind it then, whether it praises or criticises; code states the status instead.
Who the company competes with, an advantage given to rivals and a quoted filing phrase are facts and stay. A fact and a
verdict in one sentence are parted only at a clear clause boundary, and only when a full sentence is left.

This reads words, not meaning: a verdict in unusual words ("hard for anyone to copy") gets through.
"""

import re
from typing import List, NamedTuple, Sequence, Tuple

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
# "Could weaken its competitive position": a risk to it, not a rating of it. The position has to be what the risk is to, and
# any adjective but a neutral one rates it ("its hard-won competitive advantage"); a moat or a named mechanism is a claim.
_POSITION = (r"(?:(?:overall|current|existing|long-term|own) )?competitive (?:position(?:s|ing)?|advantages?|edge)\b"
             r"(?!,? (?:is|are|was|were|has|remains?|stays?|looks?|appears?|seems?|which)\b)")
_OWNER = r"(?:its|their|the(?: company['’]s)?|[\w-]+['’]s) "
_HARM = r"(?:harm|hurt|weaken|erode|impair|damage|undermine|threaten|jeopardi[sz]e)"
_AT_RISK = re.compile(
    rf"\b(?:(?:could|may|might|would|can) (?:(?!not\b|never\b)[\w-]+ ){{0,3}}?(?:{_HARM}|affect|impact|reduce|pressure|lose|cost)|"
    rf"(?:and|or) {_HARM}|threatens?|threatening|threats? to|endangers?|jeopardi[sz]es?|loss of|losing|erosion of|eroding|weakening) "
    rf"(?:it |the company )?(?:(?:{_OWNER})?|(?:(?:[\w'’-]+ ){{0,3}}[\w'’-]+(?:, and |, or |, | and | or )){{1,3}}{_OWNER}|"
    rf"{_OWNER}(?:(?:[\w-]+ ){{0,2}}[\w-]+(?:, and |, or |, | and | or )){{1,3}}){_POSITION}",
    re.IGNORECASE,
)
_NO_RISK = re.compile(r"(?:\b(?:no|not|never|nothing|nobody|none|little|unlikely|without|hardly|minimal)|n['’]t) (?:[\w-]+ ){0,3}$",
                      re.IGNORECASE)

# Rivals hold the advantage: they are its owner, the subject of a verb of holding that leads straight to it, or handed it.
_ADJECTIVES = (r"(?:(?!(?:to|because|giving|as|so|since|for|by|of|than|failed|limited|no|not|little|few|its?|the|has|have|holds?|"
               r"enjoys?|possess(?:es)?|wields?|retains?|commands?|benefits?)\b)[\w-]+,? ){0,6}")
_NO_COMPANY = r"(?:(?!\b(?:the company|its?|but|no|not|without|lacks?|because|unlike)\b)[^;.])"
_THEIRS = re.compile(rf"\b{_RIVAL}(?:s['’]|['’]s) {_ADJECTIVES}$", re.IGNORECASE)
_HANDED = re.compile(
    rf"\b(?:gives?|giving|leaves?|leaving|hands?|handing|offers?|offering) (?:[\w-]+ ){{0,3}}?{_RIVAL}s? {_ADJECTIVES}$", re.IGNORECASE)
_HOLD = re.compile(
    rf"\b{_RIVAL}s\b(?:,? (?:that|who|which))?{_NO_COMPANY}{{0,80}}? "
    rf"(?:have|hold|enjoy|possess|wield|retain|command|benefit from) {_ADJECTIVES}$"
    rf"|\b{_RIVAL}\b(?:,? (?:that|who|which))?{_NO_COMPANY}{{0,80}}? "
    rf"(?:has|holds|enjoys|possesses|wields|retains|commands|benefits from) {_ADJECTIVES}$",
    re.IGNORECASE)
# "Rivals with a cost advantage" are met or are the subject; "leads its peers with a moat" says how the company does it.
_WITH = re.compile(rf"\b{_RIVAL}s? (?:with|enjoying|holding|having|whose) {_ADJECTIVES}$", re.IGNORECASE)
_MEETS = re.compile(
    r"(?:^|, )(?:(?:the|its|their|many|most|some|several|other|large|larger|big|bigger|small|smaller|established|global|local|"
    r"national|regional|new|newer|(?:well|better)-\w+) ){0,3}$"
    r"|\b(?:compet(?:es?|ing|ed|ition)|fac(?:es?|ing|ed)|pressure|threats?|challenged?|up|lags?|trails?|behind|"
    r"there (?:are|is)|because of|due to|los(?:es?|ing|t)(?: [\w-]+){1,3} to)(?: \w+ly)? (?:(?:with|against|from|by) )?(?:[\w-]+ ){0,4}$", re.IGNORECASE)
_HELD_BY_RIVALS = re.compile(rf"^ (?:(?:held|enjoyed|possessed) by|of) (?:[\w-]+ ){{0,3}}?{_RIVAL}s?\b", re.IGNORECASE)
# "Visa is a global company that has ...": the company itself, described
_IS_ONE = re.compile(r"(?<!\bthere )\b(?:is|are|was|were|as|remains?|becomes?|became) (?:an? |the |one of the )?(?:[\w-]+ ){0,3}$", re.IGNORECASE)
_COMPARED = re.compile(r"\b(?:unlike|over|against|than|versus|to|from|among|beyond|with) (?:[\w-]+ ){0,3}$", re.IGNORECASE)

_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”")
# Bold text is a label when a sentence follows it; "**Switching costs** are high" is one sentence.
_LINE_START = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)"
                         r"(\*\*[^*]+[:.]\*\*\s+(?=\S)|\*\*[^*]+\*\*(?::\s*(?=\S)|\s+(?=[A-Z{\"“(\d])))?")
_BOUNDARY = re.compile(r"\s*;\s*|,?\s+(?P<main>but|while)\s+|,\s+(?P<sub>indicating|suggesting|which)\s+", re.IGNORECASE)
_NOT_A_BOUNDARY = re.compile(r"\bnot (?:only|just|merely|simply)\b|\b(?:nothing|anything|all|none) but\b|"
                             r"\bnot\b[^,;]*? but\b", re.IGNORECASE)
_SOFT = re.compile(r"(?:suggest|indicat|signal|reflect|impl(?:y|ies)|underscor|highlight|point)", re.IGNORECASE)
_LISTED = (r"(?:is|are|was|were|has|have|had|can|could|will|would|may|might|does|do|did|remains?|stands?|stood|grew|grows?|rose|"
         r"rises?|fell|falls?|sells?|sold|operates?|competes?|faces?|generates?|reports?|serves?|earns?|relies|rely|derives?|"
         r"offers?|provides?|holds?|held|maintains?|shows?|carr(?:y|ies)|makes?|made|runs?|ran|owns?|spends?|spent|trades?|"
         r"exceeds?|supports?|covers?|comes?|came|leaves?|left|gives?|gave|keeps?|kept|buys?|bought|builds?|built|depends?|"
         r"includes?|accounts?|continues?|requires?|exhibits?|benefits?|raises?|creates?|limits?|means?|poses?|underscores?|"
         r"suggests?|weighs?|reflects?|increases?|reduces?|uses?|plans?|expects?|believes?|delivers?|produces?|achieves?|yields?|"
         r"drives?|allows?|helps?|needs?|targets?|focuses|indicates?|appears?|seems?|looks?|brings?|adds?|pays?|paid|leads?|led|"
         r"lies|rests?|sits?|sets?|begins?|began|becomes?|became|takes?|took|gets?|got|goes|went|sees?|saw|"
           r"hinges?|stays?|improves?|writes?)")
_VERB = rf"(?:{_LISTED}|\w{{2,}}ed)"
_FULL = re.compile(rf"^(?!{_VERB}\b)(?:(?!\b(?:that|which|who)\b).)*?[\w'’)}}_-]+ (?:\w+ly )?{_VERB}\b", re.IGNORECASE)
_INSERTED = re.compile(r"^(?:not\b|(?:[\w'’-]+ ){0,3}[\w'’-]+, )", re.IGNORECASE)
_DEPENDENT = re.compile(r"^(?:although|though|even though|while|whereas|if|because|since|as|when|despite|given|unless|with)\b[^,]*$",
                        re.IGNORECASE)
_HANGING = re.compile(r"\b(?:and|or|of|to|the|a|an|with|by|for|in|on|as|that|which|is|are|was|were|has|have)$", re.IGNORECASE)
# How a clause may open when it has to stand alone; anything else could be the second half of a shared subject.
_OWN_SUBJECT = re.compile(r"^(?:the|its?|their|they|a|an|each|every|most|many|some|free|revenues?|sales|net|gross|operating|cash|"
                          r"margins?|management|demand|earnings|growth|debt|customers?|competition|competitors?|rivals?)\b", re.IGNORECASE)
# "This raises concerns" leans on the sentence before; "This increased spending weighs on cash" names its own subject.
_LEANS_BACK = re.compile(rf"^(?:As such,|It is therefore\b|Its (?:lack|absence)\b|(?:This|That|These|Such)\s+(?:a )?"
                         rf"(?:{_LISTED}|raised|caused|"
                         r"lack|absence|uncertainty|gap|weakness|strength|position|advantage|ambiguity)\b)")


_HANGS_ON = ("which", "indicating", "suggesting")  # such a clause goes with the one before it


class MoatScreen(NamedTuple):
    text: str
    removed: int  # sentences that are gone
    shortened: Tuple[str, ...]  # what is left of each sentence that lost a clause


class _Clause(NamedTuple):
    lead: str  # the punctuation and connecting word before it
    word: str  # that word: "but", "while", "which", ...; ";"; "" for the first clause
    text: str
    verdict: bool


def without_moat_verdicts(text: str, quotes: Sequence[str] = ()) -> MoatScreen:
    """The text without its verdicts on the company's moat. `quotes` are the verified filing quotes: a phrase copied from one
    is the filing's own. Bullets and bold labels are kept, a label that names the moat goes."""
    lines: List[str] = []
    removed = 0
    shortened: List[str] = []
    for line in text.split("\n"):
        start = _LINE_START.match(line)
        prefix, label = start.group(1), start.group(2) or ""
        kept: List[str] = []
        # a removed sentence takes the connector of the next one with it; "This raises concerns" points at a verdict cut off
        # the end of the sentence before it just as well
        after_removed = verdict_was_last = False
        if label and _VERDICT.search(label):
            removed += label.strip(" *:").endswith((".", "!"))
            label = ""
        sentences = [s for s in split_sentences(line[start.end():]) if s.strip()]
        for sentence in sentences:
            left, lost_its_end = ("", True) if verdict_was_last and _LEANS_BACK.match(sentence) else _cut(sentence, quotes)
            if not left:
                removed += 1
                after_removed = verdict_was_last = True
                continue
            verdict_was_last = lost_its_end
            kept.append(drop_connector(left) if after_removed else left)
            if left != sentence:
                shortened.append(kept[-1])
            after_removed = False
        if kept:
            lines.append(prefix + label + " ".join(kept))
        elif not sentences:
            lines.append(line)
    return MoatScreen(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip(), removed, tuple(shortened))


def cut_verdict(sentence: str, quotes: Sequence[str] = ()) -> str:
    """The sentence as it is when it holds no verdict, else what is left of it as a full sentence, else ""."""
    return _cut(sentence, quotes)[0]


def _cut(sentence: str, quotes: Sequence[str]) -> Tuple[str, bool]:
    """(what is left, whether its end is gone)."""
    clauses = _clauses(sentence, quotes)
    if not any(clause.verdict for clause in clauses):
        return sentence, False
    kept = _kept(clauses)
    if not kept or _splits_what_belongs_together(clauses, kept):
        return "", True
    lost_its_end = kept[-1] is not clauses[-1]
    left = kept[0].text + "".join(clause.lead + clause.text for clause in kept[1:])
    if lost_its_end:
        left = left.rstrip(" ,;:.") + "."
    if kept[0] is not clauses[0]:
        left = drop_connector(left)
        left = left[0].upper() + left[1:]
    balanced = left.count("(") == left.count(")") and left.count("**") % 2 == 0
    return (left, lost_its_end) if balanced and not _HANGING.search(left.rstrip(".")) else ("", True)


def _kept(clauses: Sequence[_Clause]) -> List[_Clause]:
    kept: List[_Clause] = []
    parent_kept = True
    for clause in clauses:
        if clause.word in _HANGS_ON:
            soft = clause.word != "which" or _SOFT.match(clause.text)
            if parent_kept and not clause.verdict and not soft:
                kept.append(clause)
            continue
        stands_alone = parent_kept or (clause.word in (";", "but") and _stands_alone(clause.text))
        parent_kept = not clause.verdict and stands_alone
        if parent_kept:
            kept.append(clause)
    return kept


def _splits_what_belongs_together(clauses: Sequence[_Clause], kept: Sequence[_Clause]) -> bool:
    """The cut would leave half a sentence: "The company, but not its rivals, has ...", "The stores, while many, give ...",
    "The company, which has no moat, grew", "three strengths: cash; a moat"."""
    opens = kept[0].text
    if _DEPENDENT.match(opens) or len(opens.split()) < 2 or (":" in opens and any(clause.word == ";" for clause in clauses)):
        return True
    in_doubt = kept[0] is not clauses[0] or any(clause.word in _HANGS_ON for clause in clauses) or any(
        _INSERTED.match(clause.text) for clause in clauses if clause not in kept and clause.word in ("but", "while"))
    if in_doubt and not _reads_whole(opens):
        return True
    for before, clause in zip(clauses, clauses[1:]):  # "is not leverage, but the lack of a moat"
        if clause.verdict and clause.word == "but" and re.search(r"\bnot\b", before.text) and not _reads_whole(clause.text):
            return True
    after = clauses[clauses.index(kept[-1]) + 1:]
    return bool(after) and after[0].word in _HANGS_ON and kept[-1].word not in _HANGS_ON and not _reads_whole(kept[-1].text)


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
    # "Its peers, which have cost advantages": whose advantage it is stands in the clause before
    said_of = [seen[starts[n - 1]:starts[n]] if word == "which" else "" for n, word in enumerate(words)]
    return [_Clause(lead, word, sentence[a:b], _is_verdict(seen[a:b], of))
            for lead, word, a, b, of in zip(leads, words, starts, ends, said_of)]


def _is_verdict(clause: str, said_of: str = "") -> bool:
    clause = _AT_RISK.sub(lambda m: m.group(0) if _NO_RISK.search(clause[:m.start()]) else " ", clause)
    return any(not _is_the_rivals(clause, match, said_of) for match in _VERDICT.finditer(clause))


def _is_the_rivals(clause: str, verdict: re.Match, said_of: str) -> bool:
    before = said_of + clause[:verdict.start()]
    if _HELD_BY_RIVALS.match(clause[verdict.end():]) or _THEIRS.search(before) or _HANDED.search(before):
        return True
    if (met := _WITH.search(before)) is not None:
        return bool(_MEETS.search(before[:met.start()])) and not _IS_ONE.search(before[:met.start()])
    holder = _HOLD.search(before)
    if holder is None or _IS_ONE.search(before[:holder.start()]):
        return False
    linked = re.match(rf"{_RIVAL}s?,? (?:that|who|which)\b", holder.group(0), re.IGNORECASE)
    return bool(linked) or not _COMPARED.search(before[:holder.start()])


def _stands_alone(text: str) -> bool:
    text = drop_connector(text[0].upper() + text[1:]) if text else ""
    if _LEANS_BACK.match(text):
        return False
    own_subject = _OWN_SUBJECT.match(text) or re.match(r"[A-Z{_]", text) and not re.match(rf"(?i:{_VERB})\b", text)
    return bool(own_subject) and _reads_whole(text)


def _reads_whole(text: str) -> bool:
    return bool(_FULL.search(SLOT.sub("_", text))) and not _DEPENDENT.match(text)


__all__ = ["MoatScreen", "cut_verdict", "without_moat_verdicts"]
