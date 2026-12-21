"""Checks that an LLM-proposed quote and its numbers really appear in the filing chunks it cites.

The model's wording is only used to find the passage: a match returns the filing's own text for that
place (the span), which is what a report shows as the quote. A near-verbatim match is rejected when the
model's words and the span differ on a word that changes meaning (a negation, a modal, a direction) or on
a number, so a dropped "not" can never pass as evidence.
"""

import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, List, Mapping, NamedTuple, Optional, Sequence

QUOTE_FUZZY_COVERAGE = 0.85
MIN_QUOTE_WORDS = 4
SEGMENT_JOINER = " … "

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z0-9]+")
_ELLIPSIS = re.compile(r"\.\.\.|…|\[\.\.\.\]")
_SEGMENT_EDGE = " .,;:\"'“”‘’"

# Words whose presence or absence flips what a sentence says. General English and accounting language,
# not any one filer's wording. "t" is the tail of a split contraction (don't, won't, can't).
MEANING_WORDS = frozenset({
    # negation
    "not", "no", "never", "nor", "none", "neither", "without", "cannot", "unless", "except", "t",
    # modality
    "may", "might", "could", "can", "will", "would", "should", "shall", "must",
    # direction
    "increase", "increased", "increases", "increasing",
    "decrease", "decreased", "decreases", "decreasing",
    "higher", "lower", "more", "less", "fewer", "greater",
    "gain", "gains", "loss", "losses",
    "rise", "rose", "risen", "rises", "rising",
    "fall", "fell", "fallen", "falls", "falling",
    "decline", "declined", "declines", "declining",
    "favorable", "unfavorable", "positive", "negative",
})


class _Token(NamedTuple):
    word: str
    start: int
    end: int


@dataclass(frozen=True)
class QuoteMatch:
    """The pooled chunk that holds a quote, and the filing's own text for the matched place."""

    chunk: Mapping[str, Any]
    span: str


def _tokens(text: str) -> List[_Token]:
    return [_Token(m.group(0).lower(), m.start(), m.end()) for m in _WORD.finditer(text)]


def _segments(quote: str) -> List[List[str]]:
    parts = [p.strip(_SEGMENT_EDGE) for p in _ELLIPSIS.split(quote)]
    return [[t.word for t in _tokens(p)] for p in parts if p]


def match_quote(quote: str, chunk_text: str, allow_fuzzy: bool = True) -> Optional[str]:
    """The filing's text where `quote` appears in `chunk_text`, or None.

    Matching is on lowercase words, so case, punctuation, curly quotes and dashes do not matter. Ellipses
    split the quote into segments that must each match, in order. With `allow_fuzzy`, a segment that is
    not word-for-word passes if >= 85% of its words appear in a same-length window, every number matches
    and no meaning word differs; the span is then the filing's window, not the model's words.
    """
    if not isinstance(quote, str) or not isinstance(chunk_text, str):
        return None
    segments = _segments(quote)
    if not segments or sum(len(s) for s in segments) < MIN_QUOTE_WORDS:
        return None
    hay = _tokens(chunk_text)
    hay_words = [t.word for t in hay]
    ends_sentence = quote.rstrip(_SEGMENT_EDGE.replace(".", "")).endswith((".", "!", "?"))
    spans: List[str] = []
    cursor = 0
    for k, needle in enumerate(segments):
        found = _exact_match(needle, hay_words, cursor)
        if found is None and allow_fuzzy:
            found = _fuzzy_match(needle, hay_words, cursor)
        if found is None:
            return None
        first, last = found
        last_segment = k == len(segments) - 1
        spans.append(_span_text(chunk_text, hay[first], hay[last], ends_sentence and last_segment))
        cursor = last + 1
    return SEGMENT_JOINER.join(spans)


def verify_quote(quote: str, chunk_text: str, allow_fuzzy: bool = True) -> bool:
    """True if `quote` appears in `chunk_text` verbatim (after normalization) or near-verbatim."""
    return match_quote(quote, chunk_text, allow_fuzzy) is not None


def _edge_word_matches(quoted: str, filed: str, first: bool) -> bool:
    """A quote cut mid-word (by the model, or by a quote-length cap) still lines up: its first word may be
    the end of the filing's word and its last word the start of one. A number must match whole."""
    if quoted == filed:
        return True
    if quoted.isdigit() or filed.isdigit():
        return False
    return filed.endswith(quoted) if first else filed.startswith(quoted)


def _with_cut_edges(needle: List[str], window: List[str]) -> List[str]:
    """`needle` with a cut first / last word replaced by the window's whole word it belongs to."""
    words = list(needle)
    if words[0] not in window:
        words[0] = next((w for w in window if _edge_word_matches(words[0], w, first=True)), words[0])
    if words[-1] not in window:
        words[-1] = next((w for w in reversed(window) if _edge_word_matches(words[-1], w, first=False)), words[-1])
    return words


def _exact_match(needle: List[str], hay: List[str], cursor: int) -> Optional[tuple]:
    size = len(needle)
    for start in range(cursor, len(hay) - size + 1):
        window = hay[start:start + size]
        if window[1:-1] != needle[1:-1] if size > 1 else False:
            continue
        if _edge_word_matches(needle[0], window[0], first=True) and _edge_word_matches(needle[-1], window[-1], first=False):
            return start, start + size - 1
    return None


def _fuzzy_match(needle: List[str], hay: List[str], cursor: int) -> Optional[tuple]:
    """Near-verbatim match in a same-length window (+2 words of slack): the quote and the window are
    aligned word by word, >= 85% of the quote's words must align in order, and no gap inside the
    alignment may hold a meaning word or a number. The best-aligned window wins (earliest on a tie)."""
    size = len(needle)
    if size > len(hay) - cursor:
        return None
    target = Counter(needle)
    numbers = [w for w in target if any(ch.isdigit() for ch in w)]
    best: Optional[tuple] = None
    best_hit = 0
    for start in range(cursor, len(hay) - size + 1):
        window = hay[start:start + size + 2]
        counts = Counter(window)
        if any(counts[n] < target[n] for n in numbers):
            continue
        if sum(min(cnt, counts[w]) for w, cnt in target.items()) / size < QUOTE_FUZZY_COVERAGE - 2 / size:
            continue  # cheap bag-of-words pre-filter before the alignment (two cut edge words allowed)
        aligned = _align(_with_cut_edges(needle, window), window)
        if aligned is None:
            continue
        hit, first, last = aligned
        if hit > best_hit:
            best, best_hit = (start + first, start + last), hit
    return best


def _align(needle: List[str], window: List[str]) -> Optional[tuple]:
    """(aligned words, first, last window index of the aligned part), or None when the quote's first or
    last word does not line up, fewer than 85% of its words align in order, or a gap changes meaning.
    Filing words outside the quote's two ends are slack and ignored; any other unmatched word, on either
    side, is checked."""
    opcodes = SequenceMatcher(a=needle, b=window, autojunk=False).get_opcodes()
    equal = [op for op in opcodes if op[0] == "equal"]
    if not equal or equal[0][1] != 0 or equal[-1][2] != len(needle):
        return None  # the quote's first and last words must line up, so the span covers the whole quote
    hit = sum(i2 - i1 for _, i1, i2, _, _ in equal)
    if hit / len(needle) < QUOTE_FUZZY_COVERAGE:
        return None
    for k, (tag, i1, i2, j1, j2) in enumerate(opcodes):
        if tag == "equal":
            continue
        edge = k == 0 or k == len(opcodes) - 1
        if edge and tag == "insert":
            continue  # filing words before the quote's first word or after its last: slack
        if _changes_meaning(needle[i1:i2]) or _changes_meaning(window[j1:j2]):
            return None
    return hit, equal[0][3], equal[-1][4] - 1


def _changes_meaning(words: List[str]) -> bool:
    return any(w in MEANING_WORDS or any(ch.isdigit() for ch in w) for w in words)


def _span_text(text: str, first: _Token, last: _Token, ends_sentence: bool = False) -> str:
    """The filing's text from the first to the last matched word, keeping a leading "$", a trailing "%",
    the ")" that closes a "(" inside the span and, when the quote ends a sentence, the filing's own
    closing mark; whitespace runs collapsed."""
    start, end = first.start, last.end
    if start > 0 and text[start - 1] == "$":
        start -= 1
    if end < len(text) and text[end] == "%":
        end += 1
    if end < len(text) and text[end] == ")" and text.count("(", start, end) > text.count(")", start, end):
        end += 1
    if ends_sentence and end < len(text) and text[end] in ".!?":
        end += 1
    return " ".join(text[start:end].split())


def _canonical_number(token: str) -> str:
    return token.replace(",", "").rstrip("0").rstrip(".") if "." in token else token.replace(",", "")


def numbers_supported(text: Optional[str], evidence_texts: Sequence[str]) -> bool:
    """True if every number in `text` also appears in the evidence (commas / trailing zeros ignored)."""
    if not text:
        return True
    claimed = {_canonical_number(n) for n in _NUMBER.findall(text)}
    if not claimed:
        return True
    available = {_canonical_number(n) for t in evidence_texts for n in _NUMBER.findall(t or "")}
    return claimed <= available


def find_quote_chunk(
    quote: str, claimed_chunk_id: str, pool: Mapping[str, Mapping[str, Any]]
) -> Optional[QuoteMatch]:
    """The pooled chunk that holds `quote` and the filing's span: the claimed chunk (near-verbatim
    allowed), else the first other chunk that holds it word for word."""
    claimed = pool.get(claimed_chunk_id)
    if claimed is not None:
        span = match_quote(quote, claimed["content"])
        if span is not None:
            return QuoteMatch(chunk=claimed, span=span)
    for cid, chunk in pool.items():
        if cid == claimed_chunk_id:
            continue
        span = match_quote(quote, chunk["content"], allow_fuzzy=False)
        if span is not None:
            return QuoteMatch(chunk=chunk, span=span)
    return None


__all__ = [
    "MEANING_WORDS",
    "MIN_QUOTE_WORDS",
    "QUOTE_FUZZY_COVERAGE",
    "QuoteMatch",
    "find_quote_chunk",
    "match_quote",
    "numbers_supported",
    "verify_quote",
]
