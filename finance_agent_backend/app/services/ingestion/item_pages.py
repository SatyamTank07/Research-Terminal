"""Items placed from the filing's own index and printed page numbers, for 10-Ks without usable "Item N" headings.

An integrated report (Honeywell) orders its content by topic and maps it to the 10-K items only in a "Form 10-K
Cross-Reference Index" ("15 - 29, 40 - 48  ITEM 7  Management's Discussion ..."). Another layout (Chevron) keeps the
item headings but their bodies only say the index "is presented in the Financial Table of Contents", a second table of
contents listing the MD&A, the statements and the notes with their pages. Both give pages:

  pages        the filing split at its CSS page breaks; a page's number is the one its footer (else header) prints. Only
               plain numbers name a page: a prefixed one ("F-7") or one an earlier page already printed (numbering that
               restarts) is a page of another sequence the index does not list, so it has no number;
  item ranges  from the cross-reference index: an explicit range as listed; a single page runs to the page before the
               next page the index lists, never into another item's explicit range beyond its own first page. From a
               named index the items point to: each group (a header line, then "title page" entries) goes to the item
               whose title has at least half the header's words (filler words aside), a group matching none stays with
               the group before; a group runs to the next group's first page, the last one to the page before the next
               "Item N" heading;
  owners       each unit on an item's pages belongs to that item; on a page several items share, to the item whose start
               came last before it (its title printed as a heading on its first page, else that page's top).

The ingestion eval (evals/ingestion/html_pages.py) has its own copy of the rule, so a bug here is not graded by itself.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# The official Form 10-K item titles (Regulation S-K).
ITEM_TITLES: Dict[str, str] = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity, Related Stockholder Matters and Issuer Purchases of Equity Securities",
    "6": "Reserved", "7": "Management's Discussion and Analysis of Financial Condition and Results of Operations",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk", "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants on Accounting and Financial Disclosure", "9A": "Controls and Procedures",
    "9B": "Other Information", "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance", "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management and Related Stockholder Matters",
    "13": "Certain Relationships and Related Transactions, and Director Independence",
    "14": "Principal Accountant Fees and Services", "15": "Exhibits and Financial Statement Schedules", "16": "Form 10-K Summary",
}

FOOTER_MAX_WORDS = 8
_LEADING_NUMBER = re.compile(r"^(\d{1,3})(?:\s+.*)?$")  # "29 Honeywell International Inc.", "6 2025 FORM 10-K"
_TRAILING_NUMBER = re.compile(r"^(?:.*\D)?\s*(\d{1,3})$")
_PREFIXED_NUMBER = re.compile(r"^[A-Za-z]{1,3}[-–]\d{1,3}$")  # "F-7", "A-3": a page of an appendix numbered on its own
_PAGES = r"\d{1,3}(?:\s*[-–]\s*\d{1,3})?(?:\s*,\s*\d{1,3}(?:\s*[-–]\s*\d{1,3})?)*"
# An index line names an item and its pages, in either order: "15 - 29,40 - 48 ITEM 7 Management's ..." (Honeywell)
# or "Item 7. Management's ... 7-22" (GE). A line with no pages ("Not applicable", "(a)") places nothing.
_CROSS_REFERENCE_ROW = re.compile(rf"^(?P<pages>{_PAGES})\s+ITEM\s+(?P<item>\d{{1,2}}[A-C]?)\b\.?\s*(?P<title>.*)$", re.IGNORECASE)
_CROSS_REFERENCE_ROW_ITEM_FIRST = re.compile(rf"^ITEM\s+(?P<item>\d{{1,2}}[A-C]?)\b\.?\s*(?P<title>.*?)\s+(?P<pages>{_PAGES})$", re.IGNORECASE)
CROSS_REFERENCE_MIN_ITEMS = 5
_INDEX_ENTRY = re.compile(r"^(?P<title>.*[A-Za-z].*?)\s+(?P<page>\d{1,3})$")
GROUP_HEADER_MAX_WORDS = 14
NAMED_INDEX_MIN_ENTRIES = 3
TITLE_MATCH_SHARE = 0.5
# An item body this short that names an index points to it.
POINTER_MAX_WORDS = 250
POINTER_TO_INDEX = re.compile(
    r"(?:presented|included|contained|set forth|appears) in (?:the )?([A-Z][A-Za-z ]{2,60}?(?:Table of Contents|Index))"
)
_ITEM_HEADING = re.compile(r"^\s*item\s*\d{1,2}[a-c]?\b", re.IGNORECASE)
_FILLER = {"a", "an", "and", "of", "the", "to", "in", "for", "on", "s"}

Line = Tuple[str, Optional[int]]  # (text, printed page number)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def page_number(texts: Sequence[str]) -> Optional[int]:
    """The page number a page prints in its footer (its last text), else in its header (its first text); None for a
    page numbered with a prefix ("F-7"), which is no page of the plain sequence the index lists."""
    for text in (texts[-1], texts[0]) if texts else ():
        text = " ".join(text.split())
        words = text.split()
        if not words or len(words) > FOOTER_MAX_WORDS:
            continue
        if _PREFIXED_NUMBER.match(words[0]) or _PREFIXED_NUMBER.match(words[-1]):
            return None
        match = _LEADING_NUMBER.match(text) or _TRAILING_NUMBER.match(text)
        if match:
            return int(match.group(1))
    return None


def first_use_only(numbers: Sequence[Optional[int]]) -> List[Optional[int]]:
    """Page numbers in document order without the ones a later page reuses: numbering that restarts (an annual report
    bound after the 10-K) is another sequence, so the first page printing a number keeps it and a page printing it
    again later has none. Pages next to each other printing the same number are one page split by a page break."""
    seen: set = set()
    previous: Optional[int] = None
    out: List[Optional[int]] = []
    for number in numbers:
        if number is not None and number != previous and number in seen:
            out.append(None)
            continue
        out.append(number)
        if number is not None:
            seen.add(number)
            previous = number
    return out


def _page_list(pages: str) -> List[Tuple[int, Optional[int]]]:
    out = []
    for part in pages.split(","):
        bounds = [int(n) for n in re.findall(r"\d+", part)]
        out.append((bounds[0], bounds[1] if len(bounds) > 1 else None))
    return out


def cross_reference(lines: Sequence[Line]) -> Tuple[Dict[str, List[range]], Dict[str, str]]:
    """Item page ranges and titles from a "Form 10-K Cross-Reference Index"; empty when the filing has none."""
    rows = []
    for text, _ in lines:
        line = " ".join(text.split())
        match = _CROSS_REFERENCE_ROW.match(line) or _CROSS_REFERENCE_ROW_ITEM_FIRST.match(line)
        if match:
            rows.append((match.group("item").upper(), _page_list(match.group("pages")), match.group("title").strip()))
    if len({item for item, _, _ in rows}) < CROSS_REFERENCE_MIN_ITEMS:
        return {}, {}
    starts = sorted({start for _, pages, _ in rows for start, _ in pages})
    explicit = [range(start, end + 1) for _, pages, _ in rows for start, end in pages if end is not None]
    ranges: Dict[str, List[range]] = {}
    titles: Dict[str, str] = {}
    for item, pages, title in rows:
        titles.setdefault(item, title)
        for start, end in pages:
            if end is None:
                if any(start in r for r in explicit):
                    end = start  # inside another item's explicit range: its own first page only
                else:
                    end = next((s for s in starts if s > start), start + 1) - 1
                    later = [r.start for r in explicit if start < r.start <= end]
                    end = min(later) - 1 if later else end
            ranges.setdefault(item, []).append(range(start, end + 1))
    return ranges, titles


def _header_share(title: str, header: str) -> float:
    title_words = set(_norm(title).split()) - _FILLER
    header_words = set(_norm(header).split()) - _FILLER
    return len(title_words & header_words) / len(header_words) if header_words else 0.0


def named_index(lines: Sequence[Line], name: str, items: Sequence[str]) -> Dict[str, List[range]]:
    """Page ranges for `items` from the index called `name` ("Financial Table of Contents"); empty when not found."""
    for i, (text, _) in enumerate(lines):
        if not _norm(text).startswith(_norm(name)):
            continue
        groups: List[Tuple[str, List[int]]] = []
        for following, _ in lines[i + 1:]:
            following = " ".join(following.split())
            entry = _INDEX_ENTRY.match(following)
            if entry and groups:
                groups[-1][1].append(int(entry.group("page")))
            elif re.search(r"[A-Za-z]", following) and len(following.split()) <= GROUP_HEADER_MAX_WORDS and not following.endswith("."):
                groups.append((following, []))
            else:
                break
        groups = [(header, pages) for header, pages in groups if pages]
        if sum(len(pages) for _, pages in groups) < NAMED_INDEX_MIN_ENTRIES:
            continue
        owners: List[Optional[str]] = []
        for header, _ in groups:
            best = max(items, key=lambda item: _header_share(ITEM_TITLES.get(item, ""), header), default=None)
            matched = best if best is not None and _header_share(ITEM_TITLES.get(best, ""), header) >= TITLE_MATCH_SHARE else None
            owners.append(matched or (owners[-1] if owners else None))
        firsts = [min(pages) for _, pages in groups]
        ranges: Dict[str, List[range]] = {}
        for k, owner in enumerate(owners):
            if owner is None:
                continue
            end = firsts[k + 1] - 1 if k + 1 < len(firsts) else _page_before_next_item(lines, firsts[k])
            ranges.setdefault(owner, []).append(range(firsts[k], end + 1))
        return ranges
    return {}


def _page_before_next_item(lines: Sequence[Line], after: int) -> int:
    for text, page in lines:
        if page is not None and page > after and _ITEM_HEADING.match(text):
            return page - 1
    return max((page for _, page in lines if page is not None), default=after)


def owners(units: Sequence[Line], ranges: Mapping[str, List[range]], titles: Mapping[str, str],
           range_titles: Optional[Mapping[Tuple[str, int], str]] = None) -> List[Optional[str]]:
    """The item each unit belongs to (None when no item's pages cover it). A range starts at its title printed on its
    first page: `range_titles` (item, first page) when the range is a section of its own, else the item's title."""
    range_titles = range_titles or {}
    starts: Dict[Tuple[str, int], int] = {}
    for item, item_ranges in ranges.items():
        for r in item_ranges:
            title = _norm(range_titles.get((item, r.start)) or titles.get(item) or ITEM_TITLES.get(item, ""))
            on_page = [k for k, (_, page) in enumerate(units) if page == r.start]
            if not on_page:
                continue
            heading = next((k for k in on_page if _is_title(_norm(units[k][0]), title)), None)
            starts[(item, r.start)] = heading if heading is not None else on_page[0]
    result: List[Optional[str]] = []
    for k, (_, page) in enumerate(units):
        started = [(starts[(item, r.start)], item) for item, item_ranges in ranges.items() for r in item_ranges
                   if page is not None and page in r and starts.get((item, r.start), k + 1) <= k]
        result.append(max(started)[1] if started else None)
    return result


def _is_title(line: str, title: str) -> bool:
    return bool(line) and bool(title) and (line == title or (len(line.split()) >= 3 and title.startswith(line)))


# ---------------------------------------------------------------------------------------------------------------------
# Items whose body only points to a quoted section printed after the numbered items (Exxon Mobil: "Reference is made to
# the section entitled “Market Risks” in the Financial Section"; Deere: "See the information under the caption
# “Management's Discussion and Analysis.”"). Resolved in this order:
#   A  the item names a part with its own table of contents ("in the Financial Section"): each quoted title matches an
#      entry or a group there; an entry runs to the page before the next listed page, a group over its entries, the
#      last one to the page before the next "Item N" heading; "beginning with “X” and continuing through Note N" runs
#      from X to the end of note N;
#   B  otherwise each quoted title is found as a heading after the last "Item N" heading (never a contents line; a
#      heading inside a numbered item belongs to that item);
#      it runs to the next start any item claims or the next "Item N" heading; a heading one item claimed is not
#      claimed again;
#   C  Item 8 pointing to "the financial statements" with no Item or Note named starts at the first page carrying a
#      primary statement after the last "Item N" heading (statements printed after every numbered item); statements
#      printed inside an item (Item 15) leave the pointer as it is.
# A quoted title tied to an Item or a Note ("“Legal Proceedings” in Note 16", "Note 4 — “Derivatives”", "Item 8 “Financial
# Statements”") names content inside that Item or Note, not a section of its own, and is not read as a pointer.
# ---------------------------------------------------------------------------------------------------------------------

_QUOTED = re.compile(r"[“\"]([^”\"]{3,150}?)[”\"]")
_PART = re.compile(r"\bin the ((?:[A-Z][A-Za-z]+ ){0,3}(?:Section|Report|Supplement|Annex|Appendix))\b")
_THROUGH_NOTE = re.compile(r"continuing through (?:note|notes)\s*(\d+)", re.IGNORECASE)
_FINANCIAL_STATEMENTS = re.compile(r"financial statements", re.IGNORECASE)
_NAMES_ITEM_OR_NOTE = re.compile(r"\bitems?\s*\d{1,2}[a-c]?\b|\bnotes?\s*\d+", re.IGNORECASE)
_NOT_A_SECTION = re.compile(r"^(?:item|items|part|note|notes)\b", re.IGNORECASE)
_TIED_BEFORE = re.compile(r"\b(?:items?|notes?)\s*\d{1,2}[a-c]?\s*[—–\-:,.]?\s*$", re.IGNORECASE)
_TIED_AFTER = re.compile(r"^\s*,?\s*(?:in|of|to)\s+(?:part\s+[IV]+\s*,\s*)?(?:items?|notes?)\s*\d", re.IGNORECASE)
PART_CONTENTS_MIN_ENTRIES = 3


@dataclass(frozen=True)
class Pointer:
    item: str
    titles: Tuple[str, ...]  # the quoted section titles, in the order printed
    part: Optional[str]  # "Financial Section": the part with its own contents the titles sit in
    through_note: Optional[int]  # "... continuing through Note 20"
    statements: bool  # Item 8 pointing to "the financial statements" without naming an Item or a Note


def read_pointer(item: str, text: str) -> Optional[Pointer]:
    """The pointer an item's body makes to quoted sections printed elsewhere; None when it makes none."""
    titles = tuple(m.group(1).strip(" ,.;:") for m in _QUOTED.finditer(text)
                   if not _TIED_BEFORE.search(text[:m.start()]) and not _TIED_AFTER.match(text[m.end():]))
    titles = tuple(t for t in titles if re.search(r"[A-Za-z]{3}", t) and not _NOT_A_SECTION.match(t))
    part = _PART.search(text)
    statements = item == "8" and bool(_FINANCIAL_STATEMENTS.search(text)) and not _NAMES_ITEM_OR_NOTE.search(text)
    if not titles and not part and not statements:
        return None
    through = _THROUGH_NOTE.search(text)
    return Pointer(item, titles, part.group(1) if part else None, int(through.group(1)) if through else None, statements)


def _part_contents(lines: Sequence[Line], part: str) -> List[Tuple[str, Optional[int]]]:
    """The part's own table of contents as (title, page) entries and (header, None) groups, in order."""
    for i, (text, _) in enumerate(lines):
        if _norm(text) != _norm(part):
            continue
        heading = next((k for k in range(i + 1, min(i + 4, len(lines))) if _norm(lines[k][0]).startswith("table of contents")), None)
        if heading is None:
            continue
        entries: List[Tuple[str, Optional[int]]] = []
        for following, _ in lines[heading + 1:]:
            following = " ".join(following.split())
            entry = _INDEX_ENTRY.match(following)
            if entry:
                entries.append((entry.group("title"), int(entry.group("page"))))
            elif (re.search(r"[A-Za-z]", following) and not following[:1].isdigit()
                  and len(following.split()) <= GROUP_HEADER_MAX_WORDS and not following.endswith(".")):
                entries.append((following, None))
            else:
                break
        if sum(1 for _, page in entries if page) >= PART_CONTENTS_MIN_ENTRIES:
            return entries
    return []


def _group_end(entries: Sequence[Tuple[str, Optional[int]]], k: int) -> int:
    return next((j for j in range(k + 1, len(entries)) if entries[j][1] is None), len(entries))


def _entry_pages(entries: Sequence[Tuple[str, Optional[int]]], k: int, lines: Sequence[Line]) -> Optional[range]:
    """The pages of entry k: an entry to the page before the next listed page, a group over its entries."""
    if entries[k][1] is None:
        pages = [p for _, p in entries[k + 1:_group_end(entries, k)] if p]
        if not pages:
            return None
        start, k = min(pages), max(j for j in range(k + 1, _group_end(entries, k)) if entries[j][1] == max(pages))
    else:
        start = entries[k][1]
    page = entries[k][1]
    later = [p for _, p in entries[k + 1:] if p and p > page]
    end = later[0] - 1 if later else _page_before_next_item(lines, page)
    return range(start, end + 1) if end >= start else None


def part_ranges(pointer: Pointer, lines: Sequence[Line]) -> Tuple[List[range], Dict[int, str]]:
    """Mode A: the item's page ranges in its part's contents, and the title printed where each range starts."""
    entries = _part_contents(lines, pointer.part) if pointer.part else []
    ranges: List[range] = []
    starts: Dict[int, str] = {}
    for n, title in enumerate(pointer.titles):
        wanted = _norm(title)
        k = next((j for j, (text, _) in enumerate(entries) if _norm(text) == wanted or _is_title(_norm(text), wanted)), None)
        if k is None:
            continue
        pages = _entry_pages(entries, k, lines)
        if n == 0 and pointer.through_note is not None and pages is not None:
            note = re.compile(rf"^(?:note\s*)?{pointer.through_note}\b")
            last = next((j for j, (text, page) in enumerate(entries) if page and note.match(text.strip().lower())), None)
            last_pages = _entry_pages(entries, last, lines) if last is not None else None
            if last_pages is not None:
                pages = range(pages.start, last_pages.stop)
        if pages is not None:
            ranges.append(pages)
            starts[pages.start] = title
    return ranges, starts


def _after_the_items(units: Sequence[Line], after: int) -> int:
    """The last unit before the sections printed after the numbered items: the last "Item N" heading (or `after`)."""
    last_item = max((k for k, (text, _) in enumerate(units) if _ITEM_HEADING.match(" ".join(text.split()))), default=after)
    return max(after, last_item)


def titled_heading(units: Sequence[Line], title: str, after: int, claimed: set) -> Optional[int]:
    """Mode B: the first unit after the last "Item N" heading printing the title as a heading (not an "Item N" heading,
    not a contents line). A heading inside a numbered item (a note's "Legal Proceedings" in Item 8) is that item's."""
    wanted = _norm(title)
    for k in range(_after_the_items(units, after) + 1, len(units)):
        text = " ".join(units[k][0].split())
        if k in claimed or _ITEM_HEADING.match(text) or _INDEX_ENTRY.match(text):
            continue
        if _norm(text) == wanted or _is_title(_norm(text), wanted):
            return k
    return None


def statements_start(units: Sequence[Line], statement_pages: set, after: int) -> Optional[int]:
    """Mode C: the first unit of the first page carrying a primary statement after the last "Item N" heading."""
    start = _after_the_items(units, after)
    for k in range(start + 1, len(units)):
        if units[k][1] is not None and units[k][1] in statement_pages:
            first = k
            while first - 1 > start and units[first - 1][1] == units[k][1]:
                first -= 1
            return first
    return None
