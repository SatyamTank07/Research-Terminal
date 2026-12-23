"""Facts the model may cite in prose, as slots that code fills.

A model never types a figure. It writes a slot such as `{operating_income_FY2025}`; code checks every slot names a
known fact, fills it with the fact's formatted value, and drops any sentence holding a figure outside a slot, unless
that figure sits inside a quoted phrase that matches a filing chunk the prompt showed. So a figure can only reach
the report from the row and period it belongs to.

This module only shapes and formats facts; each agent decides which facts it offers (its own `facts.py`).
"""

import logging
import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, Hashable, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

from app.agents.shared.figures import contains_figure
from app.agents.shared.llm_call import parse_json_content
from app.agents.shared.quotes import MIN_QUOTE_WORDS, match_quote

logger = logging.getLogger("finance_agent.agents.shared.facts")

Unit = Literal["usd_m", "pct", "bps", "x", "usd_per_share", "shares_m", "days", "number"]

SLOT = re.compile(r"(\$?)\{([A-Za-z0-9_]+)\}(%?)")
_SPACED_SLOT = re.compile(r"([ \t]*)" + SLOT.pattern)
_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"“(\[{])")
_LINE_PREFIX = re.compile(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)")
_SAME_VALUE = 1e-9
MAX_PERCENT_CHANGE = 1_000.0  # beyond a ten-fold move a % change misleads; prose names the two values instead


@dataclass(frozen=True)
class Fact:
    """One citable figure. Percent facts hold percentage points (31.2 means 31.2%); money is in $ millions."""

    id: str
    label: str
    value: float
    unit: Unit
    period: Optional[int] = None
    source: Optional[Hashable] = None  # where the figure comes from, for its citation; None = computed, no source


@dataclass(frozen=True)
class WordFact:
    """One citable statement in words that code set or checked: a rating or label, or a verified filing quote.

    A rating's slot fills to its text. A `marker_only` slot (a quote) fills to nothing but its citation marker: the
    model states the point in its own words and the reader opens the quote behind it."""

    id: str
    label: str
    text: str
    source: Optional[Hashable] = None
    marker_only: bool = False


AnyFact = Union[Fact, WordFact]


def period_id(line: str, fiscal_year: int) -> str:
    return f"{line}_FY{fiscal_year}"


def change_id(line: str, fiscal_year: int) -> str:
    return f"{line}_change_FY{fiscal_year}"


class FactList:
    """An ordered set of facts by id. Missing or non-finite values are never added, so they cannot be cited."""

    def __init__(self, facts: Iterable[AnyFact] = ()):
        self._facts: Dict[str, AnyFact] = {}
        for fact in facts:
            self._put(fact)

    def __contains__(self, fact_id: str) -> bool:
        return fact_id in self._facts

    def __iter__(self):
        return iter(self._facts.values())

    def __len__(self) -> int:
        return len(self._facts)

    def get(self, fact_id: str) -> Optional[AnyFact]:
        return self._facts.get(fact_id)

    def add(
        self, fact_id: str, label: str, value: Optional[float], unit: Unit,
        period: Optional[int] = None, source: Optional[Hashable] = None,
    ) -> None:
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return
        self._put(Fact(fact_id, label, float(value), unit, period, source))

    def add_words(
        self, fact_id: str, label: str, text: Optional[str], source: Optional[Hashable] = None, marker_only: bool = False,
    ) -> None:
        if text and text.strip():
            self._put(WordFact(fact_id, label, text.strip(), source, marker_only))

    def add_period(
        self, line: str, label: str, fiscal_year: int, value: Optional[float], unit: Unit,
        source: Optional[Hashable] = None,
    ) -> None:
        self.add(period_id(line, fiscal_year), f"{label}, FY{fiscal_year}", value, unit, fiscal_year, source)

    def add_change(self, line: str, label: str, fiscal_year: int, prior_year: int) -> None:
        """The change of `line` from `prior_year` to `fiscal_year`: bps for a percent line, % for any other line.
        Nothing is added when either year is missing, a non-percent base is zero or negative (a loss or deficit
        has no meaningful % change), or the move is more than ten-fold: the two values say it better."""
        now, before = self.get(period_id(line, fiscal_year)), self.get(period_id(line, prior_year))
        if now is None or before is None:
            return
        if now.unit == "pct":
            self.add(change_id(line, fiscal_year), f"{label}, change FY{prior_year} to FY{fiscal_year}",
                     (now.value - before.value) * 100, "bps", fiscal_year)
        elif before.value > 0:
            change = (now.value - before.value) / before.value * 100
            if abs(change) <= MAX_PERCENT_CHANGE:
                self.add(change_id(line, fiscal_year), f"{label}, % change FY{prior_year} to FY{fiscal_year}",
                         change, "pct", fiscal_year)

    def _put(self, fact: AnyFact) -> None:
        held = self._facts.get(fact.id)
        if held is not None and not _same_fact(held, fact):
            logger.error(f"Fact {fact.id!r} has two values: {_described(held)} and {_described(fact)}; the first is kept.")
        self._facts.setdefault(fact.id, fact)


def _same_fact(a: AnyFact, b: AnyFact) -> bool:
    if isinstance(a, Fact) and isinstance(b, Fact):
        return a.unit == b.unit and abs(a.value - b.value) <= _SAME_VALUE * max(1.0, abs(a.value))
    return isinstance(a, WordFact) and isinstance(b, WordFact) and a.text == b.text


def _described(fact: AnyFact) -> str:
    return fact.text if isinstance(fact, WordFact) else f"{fact.value} {fact.unit}"


def merge_facts(*lists: Optional[FactList]) -> FactList:
    """One list from several agents' lists; an id with two different values keeps the first (and logs)."""
    return FactList(fact for facts in lists if facts is not None for fact in facts)


def format_fact(fact: AnyFact) -> str:
    if isinstance(fact, WordFact):
        return "" if fact.marker_only else fact.text
    v, unit = fact.value, fact.unit
    if unit == "usd_m":
        return _money(v)
    if unit == "pct":
        return f"{v:,.2f}%" if 0 < abs(v) < 1 else f"{v:,.1f}%"
    if unit == "bps":
        return f"{v:+,.0f} bps"
    if unit == "x":
        return f"{v:.2f}x" if abs(v) < 1 else f"{v:,.1f}x"
    if unit == "usd_per_share":
        a = abs(v)
        text = f"${a:,.4f}" if 0 < a < 0.01 else f"${a:,.2f}"
        return "-" + text if v < 0 else text
    if unit == "shares_m":
        return f"{v:,.1f}M" if abs(v) < 100 else f"{v:,.0f}M"
    if unit == "days":
        return f"{v:,.1f}"
    return f"{v:,.2f}"


def _money(v: float) -> str:
    sign, a = ("-" if v < 0 else ""), abs(v)
    if a == 0:
        return "$0"
    # The scale is chosen after rounding, so 999.96 reads "$1.0B", not "$1,000M".
    if round(a / 1_000, 1) >= 1_000:
        return f"{sign}${a / 1_000_000:,.1f}T"
    if round(a) >= 1_000:
        return f"{sign}${a / 1_000:.1f}B"
    return f"{sign}${a:,.1f}M" if round(a, 1) < 100 else f"{sign}${a:,.0f}M"


def format_value(value: float, unit: Unit) -> str:
    """One value in the prose format of its unit (the same as a filled slot), for code-written prose."""
    return format_fact(Fact("value", "", float(value), unit))


def render_fact_block(facts: FactList) -> str:
    """The facts as prompt lines `{id}: label = value`, so the model sees each value and the exact slot to write."""
    return "\n".join(f"{{{f.id}}}: {f.label} = {_shown(f)}" for f in facts)


def _shown(fact: AnyFact) -> str:
    return f'"{fact.text}"' if isinstance(fact, WordFact) and fact.marker_only else format_fact(fact)


@dataclass(frozen=True)
class SlotResult:
    text: str  # slots filled with formatted values
    template: str  # the kept sentences in slot form (for a later writer's context)
    dropped: int  # sentences removed for an unknown slot or a figure outside a slot
    dropped_sentences: Tuple[str, ...] = ()  # the removed sentences, word for word (what a repair call rewrites)


# A sentence that opens with one of these leans on the sentence before it; when that one is removed, the connector
# goes too so the paragraph does not open on "However, ...".
_CONNECTOR = re.compile(
    r"^(?:however|additionally|moreover|furthermore|in addition|also|as a result|consequently|therefore|thus|"
    r"meanwhile|similarly|nevertheless|still|in contrast|by contrast|conversely|that said|in turn|accordingly)"
    r"\s*,\s*",
    re.IGNORECASE,
)
_BOLD_LABEL = re.compile(r"^(\*\*[^*]+\*\*\s*)")


def screen_and_fill(
    text: Optional[str], facts: FactList, quote_sources: Sequence[str] = (), grounded: bool = False,
) -> SlotResult:
    """Keeps a sentence only if every slot names a known fact and every figure outside a slot sits inside a quoted
    phrase matching one of `quote_sources`; then fills the slots. Bullets and line structure are kept. A bold label
    opening a removed sentence moves to the next kept one, and a connector ("However,") opening the sentence right
    after a removed one is dropped. With `grounded`, every sentence must also rest on a slot or on a matching
    quoted phrase, and a quoted phrase of a few words must match a source even when it holds no figure: nothing the
    model merely knows, and no invented quote, gets through."""
    if not text or not text.strip():
        return SlotResult("", "", 0)
    filled_lines: List[str] = []
    template_lines: List[str] = []
    removed: List[str] = []
    for line in text.strip().split("\n"):
        prefix = _LINE_PREFIX.match(line).group(1)
        body = line[len(prefix):]
        kept: List[str] = []
        label, after_removed = "", False
        for sentence in _SENTENCE_BOUNDARY.split(body):
            if not _sentence_passes(sentence, facts, quote_sources, grounded):
                removed.append(sentence)
                lead = _BOLD_LABEL.match(sentence)
                if lead and not kept:
                    label = lead.group(1)
                after_removed = True
                continue
            if after_removed:
                sentence = _drop_connector(sentence)
            if label and not _BOLD_LABEL.match(sentence):
                sentence = label + sentence
            label, after_removed = "", False
            kept.append(sentence)
        if kept:
            template = prefix + " ".join(kept)
            template_lines.append(template)
            filled_lines.append(fill_slots(template, facts))
        elif not body.strip():
            template_lines.append(line)
            filled_lines.append(line)
    return SlotResult(
        "\n".join(filled_lines).strip(), "\n".join(template_lines).strip(), len(removed), tuple(removed)
    )


def _drop_connector(sentence: str) -> str:
    lead = _BOLD_LABEL.match(sentence)
    head, rest = (lead.group(1), sentence[lead.end():]) if lead else ("", sentence)
    stripped, count = _CONNECTOR.subn("", rest, count=1)
    if not count or not stripped:
        return sentence
    return head + stripped[0].upper() + stripped[1:]


REPAIR_INSTRUCTION = (
    "These sentences were removed from your text because they typed a number instead of a fact slot, or named a "
    "slot that is not listed. Rewrite each one with the same meaning, writing every figure ONLY as its slot from "
    "FACTS, exactly as listed, e.g. {example}. Never type a number. If a figure has no listed slot, leave that "
    "figure out; if nothing is left to say, return an empty string for that sentence.\n"
    'Reply with ONLY this JSON object: {{"rewrites": ["sentence 1 rewritten", "sentence 2 rewritten", ...]}} with '
    "exactly {count} strings, in the same order."
)

GROUNDED_REPAIR_INSTRUCTION = (
    "These sentences were removed from your answer because nothing checked stands behind them: they typed a number or "
    "a rating instead of its slot, named a slot that is not listed, quoted words the filing does not contain, or "
    "carried no slot at all. Rewrite each one so that it contains the slot from FACTS it rests on, exactly as listed, "
    "e.g. {example}: a figure or a rating is replaced by its slot, and a statement about what the filing says is "
    "followed by the slot of the quote that says it. Never type a number. If nothing in FACTS supports a sentence, "
    "return an empty string for it.\n"
    'Reply with ONLY this JSON object: {{"rewrites": ["sentence 1 rewritten", "sentence 2 rewritten", ...]}} with '
    "exactly {count} strings, in the same order."
)


def render_repair_prompt(sentences: Sequence[str], facts: FactList, grounded: bool = False) -> str:
    """The repair call's prompt: the removed sentences, numbered, and the facts they may cite."""
    example = next((f"{{{f.id}}}" for f in facts), "{fact_id}")
    instruction = GROUNDED_REPAIR_INSTRUCTION if grounded else REPAIR_INSTRUCTION
    lines = [instruction.format(example=example, count=len(sentences)), "", "SENTENCES"]
    lines += [f"{n}. {sentence}" for n, sentence in enumerate(sentences, start=1)]
    lines += ["", "FACTS", render_fact_block(facts)]
    return "\n".join(lines)


def screen_fields(
    texts: Mapping[str, Optional[str]],
    facts: FactList,
    quote_sources: Sequence[str] = (),
    repair: Optional[Callable[[str], str]] = None,
    clean: Optional[Callable[[str, str], str]] = None,
    grounded: bool = False,
) -> Dict[str, SlotResult]:
    """Screens and fills several fields. When sentences are removed and `repair` is given, ONE repair call gets them
    back to rewrite with slots; each rewrite replaces its sentence and the field is screened again, so a rewrite
    passes the same check (and `clean(key, text)`, e.g. date screens) as the first reply. `grounded` as in
    `screen_and_fill`. Never raises."""
    results = {key: screen_and_fill(text, facts, quote_sources, grounded) for key, text in texts.items()}
    removed = [(key, sentence) for key, result in results.items() for sentence in result.dropped_sentences]
    if not removed or repair is None:
        return results
    try:
        reply = parse_json_content(repair(render_repair_prompt([s for _, s in removed], facts, grounded)))
        rewrites = reply.get("rewrites") if isinstance(reply, dict) else None
        if not isinstance(rewrites, list) or len(rewrites) != len(removed):
            logger.warning(f"Slot repair: expected {len(removed)} rewrites, got an unusable reply; first screen kept.")
            return results
    except Exception as e:
        logger.warning(f"Slot repair call failed ({e!r}); first screen kept.")
        return results
    repaired: Dict[str, str] = {key: texts[key] or "" for key, _ in removed}
    for (key, sentence), rewrite in zip(removed, rewrites):
        new = rewrite.strip() if isinstance(rewrite, str) else ""
        repaired[key] = repaired[key].replace(sentence, new, 1)
    for key, text in repaired.items():
        text = clean(key, text) if clean is not None else text
        second = screen_and_fill(text, facts, quote_sources, grounded)
        if second.text:
            results[key] = second
    return results


def fill_slots(text: str, facts: FactList, after: Optional[Callable[[AnyFact], str]] = None) -> str:
    """Replaces every known slot with its formatted value; a "$" before or "%" after a slot is not doubled.
    `after(fact)`, when given, is appended to each value (a citation marker for the fact's own source). A marker-only
    slot takes the space before it away, so its marker sits on the word it supports."""

    def _fill(match: re.Match) -> str:
        space, dollar, fact_id, percent = match.groups()
        fact = facts.get(fact_id)
        if fact is None:
            return match.group(0)
        if isinstance(fact, WordFact) and fact.marker_only:
            return after(fact) if after is not None else ""
        value = format_fact(fact)
        if dollar and "$" not in value:
            value = "$" + value
        if percent and "%" not in value:
            value += "%"
        return space + value + (after(fact) if after is not None else "")

    return _SPACED_SLOT.sub(_fill, text)


_DOLLAR_UNITS = frozenset({"usd_m", "usd_per_share"})
_TRAILING_SYMBOL = re.compile(r"\}\s?(?:x\b|bps\b|basis points?\b|percent\b|[$%])")


def _symbol_fits(dollar: str, fact: AnyFact, percent: str) -> bool:
    """A "$" before a slot only on money, a "%" after it only on a percent fact; anything else reads wrong."""
    if isinstance(fact, WordFact):
        return not dollar and not percent
    return (not dollar or fact.unit in _DOLLAR_UNITS) and (not percent or fact.unit == "pct")


def _sentence_passes(
    sentence: str, facts: FactList, quote_sources: Sequence[str], grounded: bool = False
) -> bool:
    for dollar, fact_id, percent in SLOT.findall(sentence):
        fact = facts.get(fact_id)
        if fact is None or not _symbol_fits(dollar, fact, percent):
            return False
    if _TRAILING_SYMBOL.search(SLOT.sub("{}", sentence)):  # "{ratio}x", "{change} bps": the unit is already in
        return False
    residual = SLOT.sub(" ", sentence)
    for match in _QUOTED.finditer(residual):
        phrase = match.group(1) or match.group(2)
        must_match = grounded and len(phrase.split()) >= MIN_QUOTE_WORDS
        if not must_match and not contains_figure(phrase):
            continue
        if quote_matches(phrase, quote_sources):
            residual = residual.replace(match.group(0), " ")
        elif must_match:
            return False
    return not contains_figure(residual) and (not grounded or has_support(sentence, facts, quote_sources))


def quote_matches(phrase: str, sources: Sequence[str]) -> bool:
    return any(match_quote(phrase, source) is not None for source in sources)


def has_support(template: str, facts: FactList, quote_sources: Sequence[str] = ()) -> bool:
    """True when a screened text in slot form rests on something checked: a known slot or a matching quoted phrase."""
    if any(fact_id in facts for _, fact_id, _ in SLOT.findall(template)):
        return True
    return any(quote_matches(m.group(1) or m.group(2), quote_sources) for m in _QUOTED.finditer(template))


__all__ = [
    "AnyFact",
    "Fact",
    "FactList",
    "SLOT",
    "SlotResult",
    "Unit",
    "WordFact",
    "change_id",
    "fill_slots",
    "format_fact",
    "format_value",
    "has_support",
    "render_repair_prompt",
    "screen_fields",
    "merge_facts",
    "period_id",
    "render_fact_block",
    "screen_and_fill",
]
