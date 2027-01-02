"""The 10-K's items read straight from the original HTML, without the ingestion parser: the answer key for step 16.

The HTML is flattened into lines (one per table row or text block; inline pieces such as letter-spaced spans join
without a space). An item starts at a line opening with "Item N" followed by the item's title, on that line or the
next. The table of contents repeats every heading with only a page number after it, so each item keeps the
occurrence with the most words before the next heading: the section itself.
"""

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from bs4 import BeautifulSoup, Comment, NavigableString, Tag, XMLParsedAsHTMLWarning

from app.agents.shared.filing.sections import TEN_K_ITEM_TITLES

# Elements that start a new line; everything else (span, a, b, font, ix:nonfraction...) is inline unless it wraps one.
BLOCK_TAGS = ["div", "p", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "table", "tbody", "thead", "tr", "br", "body"]
SKIPPED_TAGS = {"script", "style", "head", "title", "ix:header"}
HEADING = re.compile(r"^[\s|*]*item\s*(\d{1,2}[a-c]?)\b[\s.:\-—–|]*", re.IGNORECASE)
TITLE_LOOKAHEAD_CHARS = 150
# An item line ending with page numbers ("... 6", "... 24-31", "... 4-7, 9-10, 71-73") lists the item, it is not it.
INDEX_ENTRY_PAGES = re.compile(r"[A-Za-z)\]]\s+(?:F-)?\d{1,3}(?:\s*[-–]\s*\d{1,3})?(?:\s*,\s*(?:F-)?\d{1,3}(?:\s*[-–]\s*\d{1,3})?)*$")
_MARKDOWN_COLUMN = re.compile(r"Col_\d+")
_WORD = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class HtmlSection:
    item: str  # "1", "1A", "7"...
    words: int
    text: str
    # "heading": its "Item N" heading; "index": the filing's own index and page numbers (html_pages); "pointer": the quoted
    # section its heading's body points to (html_pointers); "unresolved": a pointer to a quoted section never found
    located_by: str = "heading"


def words(text: str) -> List[str]:
    """The words counted on both sides (HTML and stored chunks); markdown's placeholder column names are not words."""
    return _WORD.findall(_MARKDOWN_COLUMN.sub("", text))


def _hidden(tag: Tag) -> bool:
    style = (tag.get("style") or "").replace(" ", "").lower()
    return "display:none" in style


def _lines(node: Tag, out: List[str]) -> None:
    buffer: List[str] = []

    def flush() -> None:
        line = re.sub(r"\s+", " ", "".join(buffer)).strip()
        if line:
            out.append(line)
        buffer.clear()

    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            buffer.append(str(child))
            continue
        if not isinstance(child, Tag) or child.name in SKIPPED_TAGS or _hidden(child):
            continue
        if child.name == "tr":
            flush()
            row = " ".join(cell.get_text("") for cell in child.find_all(["td", "th"]))
            buffer.append(row)
            flush()
        elif child.name in BLOCK_TAGS or child.find(BLOCK_TAGS) is not None:
            # A block, or an inline wrapper around blocks (html, ix:nonNumeric around a whole note): its own lines.
            flush()
            _lines(child, out)
        else:
            buffer.append(child.get_text(""))
    flush()


def html_lines(html: str) -> List[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    out: List[str] = []
    _lines(soup, out)
    return out


def heading_item(lines: List[str], i: int) -> Optional[str]:
    """The item whose heading line `i` is ("1A"...), or None."""
    match = HEADING.match(lines[i])
    if not match:
        return None
    item = match.group(1).upper()
    title = TEN_K_ITEM_TITLES.get(item)
    if title is None:
        return None
    if INDEX_ENTRY_PAGES.search(lines[i]):
        return None  # "Item 1A. Risk Factors 24-31": a table-of-contents / cross-reference entry, not the item
    same_line = lines[i][match.end():match.end() + TITLE_LOOKAHEAD_CHARS]
    next_line = lines[i + 1][:TITLE_LOOKAHEAD_CHARS] if i + 1 < len(lines) else ""
    pattern = re.compile(rf"[\W_]*(?:{title})", re.IGNORECASE)
    return item if pattern.match(same_line) or pattern.match(next_line) else None


def sections_from_lines(lines: List[str]) -> Dict[str, HtmlSection]:
    """Every item found, each from its heading to the next heading; the occurrence with the most words wins (a later
    one on a tie)."""
    headings = [(i, item) for i in range(len(lines)) if (item := heading_item(lines, i))]
    found: Dict[str, HtmlSection] = {}
    for k, (start, item) in enumerate(headings):
        end = headings[k + 1][0] if k + 1 < len(headings) else len(lines)
        text = "\n".join(lines[start:end])
        count = len(words(text))
        if item not in found or count >= found[item].words:
            found[item] = HtmlSection(item, count, text)
    return found


REQUIRED_FOR_INDEX = ("1", "1A", "3", "7", "7A", "8")


def sections_from_html(html: str) -> Dict[str, HtmlSection]:
    """Every item, by its "Item N" heading; an item with no heading, or whose body only points to a named index
    ("... is presented in the Financial Table of Contents"), is placed from the filing's own index instead (html_pages)."""
    from evals.ingestion import html_pages  # html_pages builds on this module's line reader

    from evals.ingestion import html_pointers

    found = sections_from_lines(html_lines(html))
    pointers = {item: m.group(1) for item, section in found.items()
                if section.words <= html_pages.POINTER_MAX_WORDS and (m := html_pages.POINTER_TO_INDEX.search(section.text))}
    titled = {item: pointer for item, section in found.items()
              if item not in pointers and section.words <= html_pointers.POINTER_MAX_WORDS
              and (pointer := html_pointers.read_pointer(item, " ".join(section.text.split("\n")[1:]) or section.text))}
    missing = [item for item in REQUIRED_FOR_INDEX if item not in found]
    if not pointers and not missing and not titled:
        return found
    lines = html_pages.paged_lines(html)
    if pointers or missing:
        titles = {item: html_pages.ITEM_TITLES[item] for item in pointers if item in html_pages.ITEM_TITLES}
        ranges = html_pages.item_ranges(lines, pointers, titles)
        placed = html_pages.sections_from_pages(lines, ranges, titles)
        for item, section in placed.items():
            if item in pointers or item not in found:
                found[item] = section
    if titled:
        positions = {item: (pointer, _position(lines, found[item].text)) for item, pointer in titled.items()}
        resolved = html_pointers.resolve(positions, lines)
        for item, pointer in titled.items():
            if item in resolved:
                found[item] = resolved[item]
            elif (pointer.titles or pointer.part) and not pointer.names_item_or_note:
                found[item] = HtmlSection(item, found[item].words, found[item].text, "unresolved")
    return found


def _position(lines, section_text: str) -> int:
    """The paged line where a section's heading sits (its first two lines matched), else the start."""
    first, second = (section_text.split("\n") + [""])[:2]
    for k in range(len(lines) - 1):
        if lines[k].text == first and (not second or lines[k + 1].text == second):
            return k
    return 0


def read_sections(path: Path) -> Dict[str, HtmlSection]:
    return sections_from_html(path.read_text(encoding="utf-8", errors="ignore"))
