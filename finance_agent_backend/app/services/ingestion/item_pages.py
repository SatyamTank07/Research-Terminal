"""Items placed from the filing's own index and printed page numbers, for 10-Ks without usable "Item N" headings.

An integrated report (Honeywell) orders its content by topic and maps it to the 10-K items only in a "Form 10-K
Cross-Reference Index" ("15 - 29, 40 - 48  ITEM 7  Management's Discussion ..."). Another layout (Chevron) keeps the
item headings but their bodies only say the index "is presented in the Financial Table of Contents", a second table of
contents listing the MD&A, the statements and the notes with their pages. Both give pages:

  pages        the filing split at its CSS page breaks; a page's number is the one its footer (else header) prints;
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
    """The page number a page prints in its footer (its last text), else in its header (its first text)."""
    for text in (texts[-1], texts[0]) if texts else ():
        text = " ".join(text.split())
        if len(text.split()) > FOOTER_MAX_WORDS:
            continue
        match = _LEADING_NUMBER.match(text) or _TRAILING_NUMBER.match(text)
        if match:
            return int(match.group(1))
    return None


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


def owners(units: Sequence[Line], ranges: Mapping[str, List[range]], titles: Mapping[str, str]) -> List[Optional[str]]:
    """The item each unit belongs to (None when no item's pages cover it)."""
    starts: Dict[Tuple[str, int], int] = {}
    for item, item_ranges in ranges.items():
        title = _norm(titles.get(item) or ITEM_TITLES.get(item, ""))
        for r in item_ranges:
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
