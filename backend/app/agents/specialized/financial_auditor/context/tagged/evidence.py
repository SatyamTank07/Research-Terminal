"""Where a filing prints an amount: what the decision step shows under each option, so that an amount from a note can be
judged by the row it stands in and not only by its label.

- A printed amount: the statement that shows it, or "a note", and the company's own tag. From a note also the note's
  title, its heading rows and the rows around the amount; an amount no table holds brings its sentence.
- A calculated amount: every part with its sign, place and tag, then the note rows of the parts.
- Per question, the other amounts the notes print for the same period under a name close to the definition: a narrower
  or wider line the options do not list.

Everything is found by the amount, its tag and its row label. No rule here knows a field or a company.
"""

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from app.agents.specialized.financial_auditor.context.tagged.confidence import STATEMENTS, amount_text
from app.agents.specialized.financial_auditor.context.tagged.definitions import FIELD_DEFINITIONS
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.options import FieldOptions, Option
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, has_unit, local
from app.services.statement_tree import FilingTree, TreeFact

ROWS_AROUND = 3  # table rows shown above and below an amount
MAX_HEADING_ROWS = 5
MAX_RELATED = 5
MIN_RELATED_SCORE = 0.6
ROW_CHARS, TITLE_CHARS, NAME_CHARS = 260, 170, 110
SENTENCE_BEFORE, SENTENCE_AFTER = 330, 200

RULE = re.compile(r"^\|[\s:|-]+\|?$")  # a table's "| :--- |" row, or an empty one
YEAR = re.compile(r"(19|20)\d\d")
PAGE_NOISE = re.compile(r"^(table of contents|\d{1,3}|see accompanying.*|.*notes? to (the )?consolidated financial "
                        r"statements.*|\(?continued\)?)$", re.I)
# Words that say nothing about which item an amount is.
COMMON_WORDS = frozenset(
    "a an and any all as at apart are before after belong by counted each every for from full gives given in into inside "
    "is it its item items later line lines most net new no none not note notes of on once one only or other others out "
    "own plus print printed prints row rows same signed so summed than that the their them there this to top total two "
    "under used uses way when where which with within without year end ended ending fiscal company companies filing "
    "filings statement statements sheet balance amount amounts reported current noncurrent long short term member "
    "including excluding value".split())
# Words many different items share: a name that has only these in common with the definition is not close to it.
SHARED_WORDS = frozenset(
    "expense income loss cost payment paid cash gain revenue asset liability account operating property gross tax "
    "benefit share stock common average weighted number proceeds sale business activity investing financing".split())


def printed_on(tree: FilingTree, fact: TreeFact) -> Optional[str]:
    """The title of the shown statement that prints the fact's amount, None when only a note does."""
    same = {other.chunk_id for other in tree.facts_by_concept.get(fact.concept, [])
            if other.period_end == fact.period_end and other.value == fact.value and other.dimensions == fact.dimensions}
    for kind, title in STATEMENTS:
        chunks = tree.statement_tables.get(kind) or []
        if chunks and chunks[0].chunk_id in same:
            return title
    return None


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _digits(text: str) -> str:
    return re.sub(r"[^\d.]", "", text or "").strip(".")


def _name(fact: TreeFact) -> str:
    members = ", ".join(local(member) for member in fact.dimensions.values())
    return (fact.row_label or local(fact.concept)).strip() + (f" [{members}]" if members else "")


def _heading(lines: Sequence[str], first: int, last: int) -> List[int]:
    """The table's heading rows: those above the first row that prints two or more amounts."""
    found: List[int] = []
    for i in range(first, last + 1):
        if RULE.match(lines[i]):
            continue
        amounts = [cell for cell in map(_digits, lines[i].split("|")[2:]) if cell and not YEAR.fullmatch(cell)]
        if found and len(amounts) >= 2:
            break
        found.append(i)
        if len(found) == MAX_HEADING_ROWS:
            break
    return found


def _row_of(lines: Sequence[str], fact: TreeFact) -> Optional[int]:
    """The table row that prints the fact: by its amount, and by its label when several rows print that amount."""
    want, label = _digits(fact.text), _letters(fact.row_label)
    rows = [i for i, line in enumerate(lines)
            if want and line.startswith("|") and want in [_digits(cell) for cell in line.split("|")]]
    labelled = [i for i in rows if label and _letters(lines[i].split("|")[1]) == label]
    return next(iter(labelled or rows), None)


def _table_rows(text: str, facts: Sequence[TreeFact]) -> List[str]:
    """Title, heading rows and the rows around these facts as their table prints them; [] when no table row does."""
    lines = text.split("\n")
    hits = [row for row in (_row_of(lines, fact) for fact in facts) if row is not None]
    if not hits:
        return []
    first, last = min(hits), max(hits)
    while first > 0 and lines[first - 1].startswith("|"):
        first -= 1
    while last + 1 < len(lines) and lines[last + 1].startswith("|"):
        last += 1
    above = [line.strip("# ").strip() for line in lines[max(0, first - 8):first] if not line.startswith("|")]
    title = [line[:TITLE_CHARS] for line in above if line and not PAGE_NOISE.match(line)][-2:]
    heading = [i for i in _heading(lines, first, last) if i <= min(hits)]
    body = [i for i in range(first, last + 1) if lines[i].startswith("|") and not RULE.match(lines[i]) and i not in heading]
    places = [body.index(hit) if hit in body else 0 for hit in hits]  # an amount in the heading: the first rows
    near = {i for at, i in enumerate(body) if any(abs(at - place) <= ROWS_AROUND for place in places)}
    out = [f'"{" / ".join(title)}"'] if title else []
    shown = heading + [i for i in body if i in near]
    for previous, i in zip([None] + shown, shown):
        if previous is not None and any(j in body for j in range(previous + 1, i)):
            out.append("| ... |")
        out.append(re.sub(r"\s+", " ", lines[i])[:ROW_CHARS])
    return out


def _sentence(texts: Sequence[str], fact: TreeFact, certain: bool = False) -> Optional[str]:
    """The sentence that prints the amount: the one with the most words of the company's own tag around it. Unless the
    fact is known to stand in these texts (`certain`), two such words are needed: the same number can mean anything."""
    if len(_digits(fact.text)) < 2:
        return None
    words = {word.lower()[:6] for word in re.findall(r"[A-Z][a-z]{3,}", local(fact.concept))}
    number = re.compile(r"(?<![\d.,])" + re.escape(fact.text) + r"(?!\d|[.,]\d)")
    best, best_score = None, -1
    for text in texts:
        for match in number.finditer(text):
            start, stop = text.rfind(". ", 0, match.start()), text.find(". ", match.end())
            start = max(start + 2 if start >= 0 else 0, match.start() - SENTENCE_BEFORE)
            stop = min(stop + 1 if stop >= 0 else len(text), match.end() + SENTENCE_AFTER)
            sentence = " ".join(text[start:stop].split())
            score = sum(word in sentence.lower() for word in words)
            if score > best_score:
                best, best_score = sentence, score
    enough = best is not None and (certain or best_score >= max(1, min(2, len(words))))
    return f'"{best}"' if enough else None


def _quoted(tree: FilingTree, facts: Sequence[TreeFact]) -> List[str]:
    """The note rows, or the sentences, that print these facts."""
    by_chunk: Dict[Optional[str], List[TreeFact]] = {}
    for fact in facts:
        by_chunk.setdefault(fact.chunk_id, []).append(fact)
    lines: List[str] = []
    sentences: List[str] = []
    for chunk_id, group in by_chunk.items():
        text = tree.texts.get(chunk_id, "") if chunk_id else ""
        rows = _table_rows(text, group)
        if rows:
            lines += ["rows of that note as printed:"] + [f"  {row}" for row in rows]
            continue
        sentences += [s for s in (_sentence([text] if text else tree.prose, fact, certain=bool(text)) for fact in group) if s]
    if sentences:
        lines += ["printed in this sentence:"] + [f"  {sentence}" for sentence in dict.fromkeys(sentences)]
    return lines


def _fact_of(tree: FilingTree, option: Option) -> Optional[TreeFact]:
    """The fact behind a printed option. A pick read from a table carries none: the filing's fact with its amount."""
    if option.candidate is not None and option.candidate.facts:
        return option.candidate.facts[0]
    label = _letters(option.labels[0]) if option.labels else ""
    same = [fact for facts in tree.facts_by_concept.values() for fact in facts
            if fact.value is not None and fact.chunk_id and not fact.dimensions
            and abs(abs(fact.value) - abs(option.value)) < 0.5]
    return min(same, key=lambda fact: (_letters(fact.row_label) != label, printed_on(tree, fact) is None), default=None)


def option_lines(tree: FilingTree, option: Option) -> List[str]:
    """What is shown under an option: where its amount, or every part of it, is printed. Nothing for "none of these" and
    for a calculation whose parts do not add up to its amount."""
    candidate = option.candidate
    if option.value is None:
        return []
    if candidate is not None and candidate.source in (Source.SUM, Source.DERIVED):
        lines = []
        for sign, fact in candidate.parts:
            place, term = printed_on(tree, fact), sign * fact.value
            where = f"{place} above" if place else "a note"
            lines.append(f"{'-' if term < 0 else '+'} {_name(fact)}: {amount_text(abs(term))} "
                         f"(printed in {where}; tag {local(fact.concept)})")
        return lines + _quoted(tree, [fact for _, fact in candidate.parts if not printed_on(tree, fact)])
    fact = _fact_of(tree, option)
    if fact is None:
        return []
    place = printed_on(tree, fact)
    line = f"printed in {f'{place} above' if place else 'a note'}; tag {local(fact.concept)}"
    return [line] + ([] if place else _quoted(tree, [fact]))


def _stem(word: str) -> str:
    word = word.lower()
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def _words(text: str) -> Set[str]:
    return {_stem(word) for word in re.findall(r"[A-Za-z]+", text)} - COMMON_WORDS


def _tag_words(concept: str) -> Set[str]:
    return {_stem(word) for word in re.findall(r"[A-Z][a-z]+|[A-Z]+(?![a-z])", local(concept))} - COMMON_WORDS


def related_lines(tree: FilingTree, options: FieldOptions) -> List[str]:
    """Other amounts of the notes, for the same dates and unit, whose tag is close to the definition; the closest first.
    Options and amounts on the shown statements are left out: the reader has those already."""
    role = FIELD_ROLES.get(options.field)
    unit = role.unit if role else "USD"
    asked = _words(options.field.replace("_", " "))
    wanted = asked | _words(FIELD_DEFINITIONS.get(options.field, ""))  # the longer wording also names what is left out
    facts: List[TreeFact] = []
    for option in options.options:
        if option.value is not None:
            found = option.candidate.facts if option.candidate is not None else ()
            facts += found or [fact for fact in [_fact_of(tree, option)] if fact is not None]
    same_dates = next((fact for fact in facts if fact.period_end), None)
    if same_dates is None:
        return []
    shown = {round(abs(v)) for v in [f.value for f in facts] + [o.value for o in options.options] if v is not None}
    closest = max((_tag_words(fact.concept) for fact in facts),
                  key=lambda words: (len(words & wanted) / max(1, len(words)), len(words & wanted)))
    asked |= closest & wanted
    asked = (asked - SHARED_WORDS) or asked

    scored: Dict[Tuple[str, Tuple[str, ...]], Tuple[float, TreeFact]] = {}
    for concept, group in tree.facts_by_concept.items():
        tag = _tag_words(concept)
        for fact in group:
            if (not fact.value or fact.hidden or len(fact.dimensions) > 1 or not has_unit(fact, unit)
                    or (fact.period_start, fact.period_end) != (same_dates.period_start, same_dates.period_end)
                    or round(abs(fact.value)) in shown):
                continue
            member = set().union(*(_tag_words(m) for m in fact.dimensions.values()))
            words = tag | member
            if not words & asked or (fact.dimensions and not member & wanted) or printed_on(tree, fact):
                continue
            score = (len(words & wanted) / len(words) + 0.5 * len(tag & closest) / max(1, len(tag | closest))
                     - (0.3 if fact.dimensions else 0.0))
            if score >= MIN_RELATED_SCORE:
                scored.setdefault((concept, tuple(fact.dimensions.values())), (score, fact))
    out: Dict[int, str] = {}
    for _, fact in sorted(scored.values(), key=lambda item: -item[0]):
        out.setdefault(round(abs(fact.value)),
                       f"{_name(fact)[:NAME_CHARS]}: {amount_text(round(fact.value))} (tag {local(fact.concept)})")
    return list(out.values())[:MAX_RELATED]
