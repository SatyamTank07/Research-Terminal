"""Items whose body only points to a quoted section printed outside the numbered items: the answer key's copy.

Exxon Mobil's Item 7A reads "Reference is made to the section entitled “Market Risks” in the Financial Section of this
report"; Deere's Item 7 "See the information under the caption “Management's Discussion and Analysis.”" The content sits
after the numbered items, so the answer key finds it the way a reader would:

  A  the item names a part with its own table of contents ("in the Financial Section"): each quoted title is matched
     to an entry or a group of that contents; an entry runs to the page before the next listed page, a group over its
     entries, the last one to the page before the next "Item N" heading; "beginning with “X” and continuing through
     Note N" runs from X to the end of note N;
  B  otherwise each quoted title is found as a heading after the last "Item N" heading (never a contents line; a
     heading inside a numbered item belongs to that item);
     it runs to the next start any item claims, or the next "Item N" heading, or the end of the filing; a heading
     claimed by an earlier item is not claimed again;
  C  Item 8 pointing to "the financial statements" with no Item or Note named starts at the first page carrying a
     primary statement (an income statement or balance sheet tagged in iXBRL) after the last "Item N" heading: the
     statements printed after every numbered item (Deere). Statements printed inside an item (Item 15) leave the
     pointer as it is.

A quoted title tied to an Item or a Note ("“Legal Proceedings” in Note 16", "Note 4 — “Derivatives”", "Item 8 “Financial
Statements”") names content inside that Item or Note, not a section of its own, and is not read as a pointer.
A pointer that names a quoted section or a part but resolves to nothing, and names no Item or Note either, is
"unresolved" (graded UNPLACED). A pointer to an Item or a Note is left as it is (graded REFERENCED).
This module never imports ingestion code: ingestion has its own copy of the rule (app/services/ingestion/item_pages.py).
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from evals.ingestion.html_pages import (
    HEADING, INDEX_ENTRY, GROUP_HEADER_MAX_WORDS, ITEM_TITLES, PagedLine, _is_title, _next_item_page, _norm,
    sections_from_pages,
)
from evals.ingestion.html_sections import HtmlSection, words

POINTER_MAX_WORDS = 250
_QUOTED = re.compile(r"[“\"]([^”\"]{3,150}?)[”\"]")
_PART = re.compile(r"\bin the ((?:[A-Z][A-Za-z]+ ){0,3}(?:Section|Report|Supplement|Annex|Appendix))\b")
_THROUGH = re.compile(r"continuing through (?:note|notes)\s*(\d+)", re.IGNORECASE)
_FINANCIAL_STATEMENTS = re.compile(r"financial statements", re.IGNORECASE)
_ITEM_OR_NOTE = re.compile(r"\bitems?\s*\d{1,2}[a-c]?\b|\bnotes?\s*\d+", re.IGNORECASE)
_NOT_A_SECTION = re.compile(r"^(?:item|items|part|note|notes)\b", re.IGNORECASE)
_TIED_BEFORE = re.compile(r"\b(?:items?|notes?)\s*\d{1,2}[a-c]?\s*[—–\-:,.]?\s*$", re.IGNORECASE)
_TIED_AFTER = re.compile(r"^\s*,?\s*(?:in|of|to)\s+(?:part\s+[IV]+\s*,\s*)?(?:items?|notes?)\s*\d", re.IGNORECASE)
CONTENTS_MIN_ENTRIES = 3


@dataclass(frozen=True)
class Pointer:
    item: str
    titles: Tuple[str, ...]  # quoted section titles, in the order printed
    part: Optional[str]  # "Financial Section": the part with its own contents the titles sit in
    through_note: Optional[int]  # "... continuing through Note 20"
    statements: bool  # Item 8 pointing to "the financial statements" without naming an Item or a Note
    names_item_or_note: bool


def read_pointer(item: str, text: str) -> Optional[Pointer]:
    """The pointer an item body makes to quoted sections elsewhere; None when it makes none."""
    titles = tuple(m.group(1).strip(" ,.;:") for m in _QUOTED.finditer(text)
                   if not _TIED_BEFORE.search(text[:m.start()]) and not _TIED_AFTER.match(text[m.end():]))
    titles = tuple(t for t in titles if re.search(r"[A-Za-z]{3}", t) and not _NOT_A_SECTION.match(t))
    part = _PART.search(text)
    names = bool(_ITEM_OR_NOTE.search(text))
    statements = item == "8" and bool(_FINANCIAL_STATEMENTS.search(text)) and not names
    if not titles and not part and not statements:
        return None
    through = _THROUGH.search(text)
    return Pointer(item, titles, part.group(1) if part else None, int(through.group(1)) if through else None, statements, names)


def _part_contents(lines: Sequence[PagedLine], part: str) -> List[Tuple[str, Optional[int]]]:
    """The part's own table of contents: (title, page) entries and (header, None) groups, in order."""
    for i, line in enumerate(lines):
        if _norm(line.text) != _norm(part):
            continue
        heading = next((k for k in range(i + 1, min(i + 4, len(lines))) if _norm(lines[k].text).startswith("table of contents")), None)
        if heading is None:
            continue
        entries: List[Tuple[str, Optional[int]]] = []
        for following in lines[heading + 1:]:
            text = following.text.strip()
            entry = INDEX_ENTRY.match(text)
            if entry:
                entries.append((entry.group("title"), int(entry.group("page"))))
            elif (re.search(r"[A-Za-z]", text) and not text[:1].isdigit() and len(text.split()) <= GROUP_HEADER_MAX_WORDS
                  and not text.endswith(".")):
                entries.append((text, None))
            else:
                break
        if sum(1 for _, page in entries if page) >= CONTENTS_MIN_ENTRIES:
            return entries
    return []


def _entry_end(entries: Sequence[Tuple[str, Optional[int]]], k: int, lines: Sequence[PagedLine]) -> int:
    """The last page of entry k (an entry, or a group over its entries)."""
    if entries[k][1] is None:
        group_end = next((j for j in range(k + 1, len(entries)) if entries[j][1] is None), len(entries))
        last = max((p for _, p in entries[k + 1:group_end] if p), default=None)
        if last is None:
            return -1
        k = max(j for j in range(k + 1, group_end) if entries[j][1] == last)
    page = entries[k][1]
    later = [p for _, p in entries[k + 1:] if p and p > page]
    return later[0] - 1 if later else _next_item_page(lines, page)


def _entry_start(entries: Sequence[Tuple[str, Optional[int]]], k: int) -> Optional[int]:
    if entries[k][1] is not None:
        return entries[k][1]
    group_end = next((j for j in range(k + 1, len(entries)) if entries[j][1] is None), len(entries))
    return min((p for _, p in entries[k + 1:group_end] if p), default=None)


def _find_entry(entries: Sequence[Tuple[str, Optional[int]]], title: str) -> Optional[int]:
    wanted = _norm(title)
    return next((k for k, (text, _) in enumerate(entries) if _norm(text) == wanted or _is_title(_norm(text), wanted)), None)


def _note_entry(entries: Sequence[Tuple[str, Optional[int]]], number: int) -> Optional[int]:
    note = re.compile(rf"^(?:note\s*)?{number}\b")
    return next((k for k, (text, page) in enumerate(entries) if page and note.match(text.strip().lower())), None)


def _part_ranges(pointer: Pointer, lines: Sequence[PagedLine]) -> Tuple[List[range], Dict[int, str]]:
    """Mode A: the item's page ranges in its part's contents, and the title printed at each range's start."""
    entries = _part_contents(lines, pointer.part) if pointer.part else []
    ranges: List[range] = []
    starts: Dict[int, str] = {}
    for n, title in enumerate(pointer.titles):
        k = _find_entry(entries, title)
        if k is None:
            continue
        start, end = _entry_start(entries, k), _entry_end(entries, k, lines)
        if n == 0 and pointer.through_note is not None:
            last = _note_entry(entries, pointer.through_note)
            if last is not None:
                end = _entry_end(entries, last, lines)
        if start is not None and end >= start:
            ranges.append(range(start, end + 1))
            starts[start] = title
    return ranges, starts


def _after_the_items(lines: Sequence[PagedLine], after: int) -> int:
    """The last line before the sections printed after the numbered items: the last "Item N" heading (or `after`)."""
    return max(after, max((k for k, line in enumerate(lines) if HEADING.match(line.text)), default=after))


def _heading_at(lines: Sequence[PagedLine], title: str, after: int, claimed: set) -> Optional[int]:
    """Mode B: the first heading printing the title after the last "Item N" heading (not an "Item N" heading, not a
    contents line). A heading inside a numbered item (a note's "Legal Proceedings" in Item 8) is that item's."""
    wanted = _norm(title)
    for k in range(_after_the_items(lines, after) + 1, len(lines)):
        text = lines[k].text
        if k in claimed or HEADING.match(text) or INDEX_ENTRY.match(text.strip()):
            continue
        if _is_title(_norm(text), wanted) or _norm(text) == wanted:
            return k
    return None


def _statements_at(lines: Sequence[PagedLine], after: int) -> Optional[int]:
    """Mode C: the first line of the first page carrying a primary statement after the last "Item N" heading (the
    statements printed after every numbered item); None when they sit inside an item (Item 15 holding them)."""
    start = _after_the_items(lines, after)
    for k in range(start + 1, len(lines)):
        if lines[k].statement_page:
            page = lines[k].page
            first = k
            while first - 1 > start and lines[first - 1].page == page and lines[first - 1].statement_page:
                first -= 1
            return first
    return None


def resolve(pointers: Mapping[str, Tuple[Pointer, int]], lines: Sequence[PagedLine]) -> Dict[str, HtmlSection]:
    """The text each pointing item points to; an item pointing to nothing found is returned "unresolved" (empty)."""
    page_ranges: Dict[str, List[range]] = {}
    range_titles: Dict[Tuple[str, int], str] = {}
    spans: List[Tuple[int, str]] = []  # (start line, item) for modes B and C
    claimed: set = set()
    for item in sorted(pointers, key=lambda i: list(ITEM_TITLES).index(i) if i in ITEM_TITLES else 99):
        pointer, at = pointers[item]
        ranges, starts = _part_ranges(pointer, lines) if pointer.part else ([], {})
        if ranges:
            page_ranges[item] = ranges
            range_titles.update({(item, page): title for page, title in starts.items()})
            continue
        found = [k for k in (_heading_at(lines, t, at, claimed) for t in pointer.titles) if k is not None]
        if found:
            claimed.update(found)
            spans += [(k, item) for k in found]
        elif pointer.statements:
            k = _statements_at(lines, at)
            if k is not None:
                spans.append((k, item))
    out: Dict[str, HtmlSection] = {}
    if page_ranges:
        for item, section in sections_from_pages(lines, page_ranges, range_titles=range_titles).items():
            out[item] = HtmlSection(item, section.words, section.text, "pointer")
    spans.sort()
    for n, (start, item) in enumerate(spans):
        nxt = spans[n + 1][0] if n + 1 < len(spans) else len(lines)
        end = next((k for k in range(start + 1, nxt) if HEADING.match(lines[k].text)), nxt)
        text = "\n".join(l.text for l in lines[start:end])
        if item in out:
            text = out[item].text + "\n" + text
        out[item] = HtmlSection(item, len(words(text)), text, "pointer")
    return out
