"""Items placed by the filing's own index and its printed page numbers: the answer key for integrated-report layouts.

Some 10-Ks print no "Item N" heading over their content. Honeywell orders its report by topic and ends with a "Form
10-K Cross-Reference Index" ("15 - 29, 40 - 48  ITEM 7  Management's Discussion ..."); Chevron's Items 7 and 8 only say
their index "is presented in the Financial Table of Contents", a second table of contents listing the MD&A, the
statements and the notes with their pages. Both give pages, so the answer key reads pages:

  pages        the HTML split at its CSS page breaks; each page's number is the one its footer prints. Only plain numbers
               name a page: a prefixed one ("F-7") or one an earlier page already printed (numbering that restarts) is a
               page of another sequence the index does not list, so it has no number;
  item ranges  from the cross-reference index (an explicit range as listed; a single page runs to the page before the
               next page the index lists, never into another item's explicit range beyond its own first page), or, for
               an item pointing to a named index, from that index's groups (a group goes to the item whose title has at
               least half the group header's words, filler words aside; a group matching none stays with the group before; a
               group runs to the next group's first page, the last one to the page before the next "Item N" heading);
  item text    every line on the item's pages; on a page several items share, a line belongs to the item whose start
               came last before it (its title printed as a heading on its first page, else that page's top).

This module never imports ingestion code: the ingestion parser has its own copy of the rule.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from evals.ingestion.html_sections import HtmlSection, HEADING, html_lines, words

PAGE_BREAK = re.compile(r"<[^>]*page-break-(?:after|before)\s*:\s*always[^>]*>", re.IGNORECASE)
FOOTER_MAX_WORDS = 8
_LEADING_NUMBER = re.compile(r"^(\d{1,3})(?:\s+.*)?$")  # "29 Honeywell International Inc.", "6 2025 FORM 10-K"
_TRAILING_NUMBER = re.compile(r"^(?:.*\D)?\s*(\d{1,3})$")
_PREFIXED_NUMBER = re.compile(r"^[A-Za-z]{1,3}[-–]\d{1,3}$")  # "F-7", "A-3": a page of an appendix numbered on its own
_PAGES = r"\d{1,3}(?:\s*[-–]\s*\d{1,3})?(?:\s*,\s*\d{1,3}(?:\s*[-–]\s*\d{1,3})?)*"
# An index line names an item and its pages, in either order: "15 - 29,40 - 48 ITEM 7 ..." or "Item 7. ... 7-22".
CROSS_REFERENCE_ROW = re.compile(rf"^(?P<pages>{_PAGES})\s+ITEM\s+(?P<item>\d{{1,2}}[A-C]?)\b\.?\s*(?P<title>.*)$", re.IGNORECASE)
CROSS_REFERENCE_ROW_ITEM_FIRST = re.compile(rf"^ITEM\s+(?P<item>\d{{1,2}}[A-C]?)\b\.?\s*(?P<title>.*?)\s+(?P<pages>{_PAGES})$", re.IGNORECASE)
CROSS_REFERENCE_MIN_ROWS = 5
INDEX_ENTRY = re.compile(r"^(?P<title>.*[A-Za-z].*?)\s+(?P<page>\d{1,3})$")
GROUP_HEADER_MAX_WORDS = 14
NAMED_INDEX_MIN_ENTRIES = 3
TITLE_MATCH_SHARE = 0.5
# An item body this short naming an index is a pointer to it (as sections.POINTER_MAX_WORDS).
POINTER_MAX_WORDS = 250
POINTER_TO_INDEX = re.compile(
    r"(?:presented|included|contained|set forth|appears) in (?:the )?([A-Z][A-Za-z ]{2,60}?(?:Table of Contents|Index))",
)


# The official Form 10-K item titles (Regulation S-K): matched against a named index's group headers.
ITEM_TITLES = {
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


@dataclass(frozen=True)
class PagedLine:
    text: str
    page: Optional[int]  # the number its page's footer prints; None when the page prints none
    statement_page: bool = False  # its page carries a primary statement (income statement or balance sheet concepts)


# Concepts printed only on a primary statement: total liabilities and equity, earnings per share.
_STATEMENT_CONCEPT = re.compile(r'name="us-gaap:(?:LiabilitiesAndStockholdersEquity|EarningsPerShare(?:Basic|Diluted))"', re.IGNORECASE)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def page_number(lines: Sequence[str]) -> Optional[int]:
    """The page number a page prints in its footer (its last line), else in its header (its first line); None for a
    page numbered with a prefix ("F-7"), which is no page of the plain sequence the index lists."""
    for line in (lines[-1], lines[0]) if lines else ():
        tokens = line.split()
        if not tokens or len(tokens) > FOOTER_MAX_WORDS:
            continue
        if _PREFIXED_NUMBER.match(tokens[0]) or _PREFIXED_NUMBER.match(tokens[-1]):
            return None
        match = _LEADING_NUMBER.match(line) or _TRAILING_NUMBER.match(line)
        if match:
            return int(match.group(1))
    return None


def _first_use_only(numbers: Sequence[Optional[int]]) -> List[Optional[int]]:
    """Numbers in document order without the ones a later page reuses (numbering that restarts is another sequence):
    the first page printing a number keeps it. Pages next to each other printing one number are a page split by a break."""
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


def paged_lines(html: str) -> List[PagedLine]:
    fragments = [(html_lines(fragment), bool(_STATEMENT_CONCEPT.search(fragment))) for fragment in PAGE_BREAK.split(html)]
    numbers = _first_use_only([page_number(lines) for lines, _ in fragments])
    out: List[PagedLine] = []
    for (lines, statement), number in zip(fragments, numbers):
        out += [PagedLine(line, number, statement) for line in lines]
    return out


def _page_list(pages: str) -> List[Tuple[int, Optional[int]]]:
    """'15 - 29,40 - 48' -> [(15, 29), (40, 48)]; a single page has no end yet: (2, None)."""
    out = []
    for part in pages.split(","):
        bounds = [int(n) for n in re.findall(r"\d+", part)]
        out.append((bounds[0], bounds[1] if len(bounds) > 1 else None))
    return out


def _cross_reference(lines: Sequence[PagedLine]) -> Tuple[Dict[str, List[range]], Dict[str, str]]:
    rows = [(m.group("item").upper(), _page_list(m.group("pages")), m.group("title").strip())
            for m in (CROSS_REFERENCE_ROW.match(l.text) or CROSS_REFERENCE_ROW_ITEM_FIRST.match(l.text) for l in lines) if m]
    if len({item for item, _, _ in rows}) < CROSS_REFERENCE_MIN_ROWS:
        return {}, {}
    starts = sorted({start for _, pages, _ in rows for start, _ in pages})
    explicit = [range(start, end + 1) for _, pages, _ in rows for start, end in pages if end is not None]
    ranges: Dict[str, List[range]] = {}
    titles: Dict[str, str] = {}
    for item, pages, title in rows:
        titles.setdefault(item, title)
        for start, end in pages:
            if end is None:
                end = next((s for s in starts if s > start), start + 1) - 1
                taken = [r for r in explicit if r.start <= end and r.stop > start and start not in r]
                inside = [r for r in explicit if start in r]
                if inside:
                    end = start  # a single page inside another item's explicit range keeps its own page only
                elif taken:
                    end = min(r.start for r in taken) - 1
            ranges.setdefault(item, []).append(range(start, end + 1))
    return ranges, titles


_FILLER = {"a", "an", "and", "of", "the", "to", "in", "for", "on", "s"}


def _overlap(title: str, header: str) -> float:
    """The share of the group header's words (filler words aside) that the item title also has."""
    title_words = set(_norm(title).split()) - _FILLER
    header_words = set(_norm(header).split()) - _FILLER
    return len(title_words & header_words) / len(header_words) if header_words else 0.0


def _named_index(lines: Sequence[PagedLine], name: str, pointers: Mapping[str, str], titles: Mapping[str, str]) -> Dict[str, List[range]]:
    """Item pages from the named index the items point to: [(item, range)], groups mapped by their header."""
    for i, line in enumerate(lines):
        if not _norm(line.text).startswith(_norm(name)):
            continue
        groups: List[Tuple[str, List[int]]] = []
        for following in lines[i + 1:]:
            text = following.text.strip()
            entry = INDEX_ENTRY.match(text)
            if entry and groups:
                groups[-1][1].append(int(entry.group("page")))
            elif re.search(r"[A-Za-z]", text) and len(text.split()) <= GROUP_HEADER_MAX_WORDS and not text.endswith("."):
                groups.append((text, []))
            else:
                break
        groups = [(header, pages) for header, pages in groups if pages]
        if sum(len(pages) for _, pages in groups) < NAMED_INDEX_MIN_ENTRIES:
            continue
        owners: List[Optional[str]] = []
        for header, _ in groups:
            best = max(pointers, key=lambda item: _overlap(titles.get(item, ""), header), default=None)
            matched = best if best and _overlap(titles.get(best, ""), header) >= TITLE_MATCH_SHARE else None
            owners.append(matched or (owners[-1] if owners else None))
        firsts = [min(pages) for _, pages in groups]
        last_end = _next_item_page(lines, firsts[-1])
        ranges: Dict[str, List[range]] = {}
        for k, owner in enumerate(owners):
            if owner is None:
                continue
            end = firsts[k + 1] - 1 if k + 1 < len(firsts) else last_end
            ranges.setdefault(owner, []).append(range(firsts[k], end + 1))
        return ranges
    return {}


def _next_item_page(lines: Sequence[PagedLine], after: int) -> int:
    """The page before the first "Item N" heading printed on a page after `after` (the end of the last index group)."""
    for line in lines:
        if line.page is not None and line.page > after and HEADING.match(line.text):
            return line.page - 1
    return max((l.page for l in lines if l.page is not None), default=after)


def item_ranges(lines: Sequence[PagedLine], pointers: Mapping[str, str], titles: Optional[Mapping[str, str]] = None) -> Dict[str, List[range]]:
    """Each item's page ranges: from a named index for the items in `pointers` (item -> index name), else from the
    cross-reference index."""
    ranges, cross_titles = _cross_reference(lines)
    ranges = dict(ranges)
    all_titles = {**cross_titles, **(titles or {})}
    for name in set(pointers.values()):
        items = {item: n for item, n in pointers.items() if n == name}
        ranges.update(_named_index(lines, name, items, all_titles))
    return ranges


def _cross_reference_titles(lines: Sequence[PagedLine]) -> Dict[str, str]:
    return _cross_reference(lines)[1]


def sections_from_pages(lines: Sequence[PagedLine], ranges: Mapping[str, List[range]],
                        titles: Optional[Mapping[str, str]] = None,
                        range_titles: Optional[Mapping[Tuple[str, int], str]] = None) -> Dict[str, HtmlSection]:
    """Each item's text: the lines on its pages, shared pages split by where each item starts (its title printed on a
    range's first page; `range_titles` gives a title per (item, first page) when a range starts at its own section)."""
    titles = {**_cross_reference_titles(lines), **(titles or {})}
    range_titles = range_titles or {}
    starts: Dict[Tuple[str, int], int] = {}  # (item, range start page) -> line index where it starts
    for item, item_ranges_ in ranges.items():
        for r in item_ranges_:
            title = _norm(range_titles.get((item, r.start)) or titles.get(item, ""))
            on_page = [k for k, l in enumerate(lines) if l.page == r.start]
            if not on_page:
                continue
            heading = next((k for k in on_page if title and _is_title(_norm(lines[k].text), title)), None)
            starts[(item, r.start)] = heading if heading is not None else on_page[0]
    texts: Dict[str, List[str]] = {}
    for k, line in enumerate(lines):
        if line.page is None:
            continue
        owners = []
        for item, item_ranges_ in ranges.items():
            for r in item_ranges_:
                if line.page in r:
                    start = starts.get((item, r.start), -1)
                    owners.append((start if start <= k else None, item))
        started = [(start, item) for start, item in owners if start is not None]
        if started:
            texts.setdefault(max(started)[1], []).append(line.text)
    return {item: HtmlSection(item, len(words("\n".join(t))), "\n".join(t), "index") for item, t in texts.items()}


def _is_title(line: str, title: str) -> bool:
    """A heading printing the item's title: the whole title, or its first words (at least three)."""
    return bool(line) and (line == title or (len(line.split()) >= 3 and title.startswith(line)))
