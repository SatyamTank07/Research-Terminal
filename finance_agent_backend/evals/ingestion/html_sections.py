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
_MARKDOWN_COLUMN = re.compile(r"Col_\d+")
_WORD = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class HtmlSection:
    item: str  # "1", "1A", "7"...
    words: int
    text: str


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


def read_sections(path: Path) -> Dict[str, HtmlSection]:
    return sections_from_lines(html_lines(path.read_text(encoding="utf-8", errors="ignore")))
