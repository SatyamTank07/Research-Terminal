"""Step 16: is each key 10-K item stored, complete and under its own label?

Each required item is graded against the same item read from the original HTML (`html_sections`), by the share of
its words stored under the item's label:
  STORED      at least MIN_STORED_SHARE of the words are stored (PASS);
  PARTIAL     some, but fewer, are stored: text was lost (FAIL);
  MISSING     the filing has the item but nothing is stored under its label (FAIL);
  REFERENCED  the item is only a pointer to a Note, another Item, the MD&A or the consolidated financial statements:
              nothing to lose, so it passes whether or not the pointer line was stored (PASS);
  UNPLACED    the item points to a part of the filing outside the numbered items (e.g. a separate "Financial Table
              of Contents"), so no item label leads to its content (FAIL);
  UNVERIFIED  no heading for the item in the HTML, but chunks are stored under its label (UNVERIFIED: nothing to
              compare, neither pass nor fail);
  NOT FOUND   no heading in the HTML and nothing stored under the label (FAIL; the 10-K form requires the item).
A share above 100% (a neighbouring section stored under the label too) is shown, not graded: nothing is lost.
"""

import math
import re
from enum import Enum
from typing import Dict, List, Mapping, Optional

from evals.ingestion.check import CheckResult
from evals.ingestion.html_sections import HtmlSection, words

# Items the agents read: Business (Strategist), Risk Factors and Legal Proceedings (Risk Analyst), MD&A (Forecaster),
# Market Risk (Risk Analyst), Financial Statements (Auditor).
REQUIRED_ITEMS = ("1", "1A", "3", "7", "7A", "8")
MIN_STORED_SHARE = 0.95
POINTER_MAX_WORDS = 250
# Words an item may keep outside its pointer sentences and still be a pointer: its heading and a short lead-in
# ("Item 3. Legal Proceedings"), not a described matter. A real description runs well past this, so a substantive item
# with a "described in Note 14" tail is graded on its stored words instead.
POINTER_MAX_OTHER_WORDS = 30
# The ways a 10-K says an item's content is printed elsewhere ("... is provided in Note 15", "refer to Item 7").
POINTER_PHRASE = re.compile(
    r"refer to|\bsee\b|incorporated (?:herein )?by reference(?: to)?|set forth (?:in|under)"
    r"|(?:included|contained|presented|discussed|provided|described|disclosed|found|reported|located|explained|appears) in"
    r"|not applicable",
    re.IGNORECASE,
)
# How far after a pointer phrase its target is read.
POINTER_TARGET_CHARS = 200
# Targets inside the filing's numbered items: another Item, a Note, the MD&A, the consolidated financial statements.
PLACED_TARGET = re.compile(
    r"\bitem\s*\d{1,2}[a-c]?\b|\bnotes?\s*\d+|\bnotes to (?:the )?(?:consolidated )?financial statements"
    r"|consolidated financial statements|\bMD&A\b|management['’]s discussion and analysis",
    re.IGNORECASE,
)


class SectionStatus(str, Enum):
    STORED = "STORED"
    PARTIAL = "PARTIAL"
    MISSING = "MISSING"
    REFERENCED = "REFERENCED"
    UNPLACED = "UNPLACED"
    UNVERIFIED = "UNVERIFIED"
    NOT_FOUND = "NOT FOUND"


PASSING = {SectionStatus.STORED, SectionStatus.REFERENCED}


def is_pointer(section: HtmlSection) -> bool:
    """Whether the item is only a pointer: short, carrying a pointer phrase and little text outside the sentences that
    carry one. A section the answer key already followed to its real text (located_by "pointer") is never one."""
    if section.located_by == "pointer" or section.words > POINTER_MAX_WORDS:
        return False
    sentences = re.split(r"(?<=[.;!?])\s+", section.text)
    others = [s for s in sentences if POINTER_PHRASE.search(s) is None]
    if len(others) == len(sentences):
        return False
    return sum(len(words(s)) for s in others) <= POINTER_MAX_OTHER_WORDS


def points_inside(section: HtmlSection) -> bool:
    """Whether any pointer phrase in the section is followed by a target inside the numbered items ("not applicable"
    points nowhere and has nothing to place)."""
    for phrase in POINTER_PHRASE.finditer(section.text):
        if phrase.group(0).lower() == "not applicable":
            return True
        if PLACED_TARGET.search(section.text[phrase.end():phrase.end() + POINTER_TARGET_CHARS]):
            return True
    return False


def grade_item(item: str, html: Optional[HtmlSection], stored_words: int) -> CheckResult:
    def result(status: SectionStatus, detail: str, cell: Optional[str] = None) -> CheckResult:
        passed = None if status is SectionStatus.UNVERIFIED else status in PASSING
        return CheckResult(f"item_{item.lower()}", passed, f"{status.value}: {detail}", cell or status.value)

    if html is None:
        if stored_words:
            return result(SectionStatus.UNVERIFIED, f"{stored_words:,} words stored, no Item {item} heading in the HTML")
        return result(SectionStatus.NOT_FOUND, f"no Item {item} heading in the HTML and nothing stored under its label")
    if html.located_by == "unresolved":
        pointer = " ".join(html.text.split())[:160]
        return result(SectionStatus.UNPLACED, f'points to a quoted section never found: "{pointer}"', "UNPLACED")
    if is_pointer(html):
        pointer = " ".join(html.text.split())[:160]
        if points_inside(html):
            return result(SectionStatus.REFERENCED, f'pointer only: "{pointer}"', "REF")
        return result(SectionStatus.UNPLACED, f'points outside the numbered items: "{pointer}"', "UNPLACED")
    if not stored_words:
        return result(SectionStatus.MISSING, f"{html.words:,} words in the HTML, nothing stored under Item {item}")
    share = stored_words / html.words
    # Rounded down, so a share just under the bar (94.9%) never reads as the bar itself.
    shown = f"{math.floor(share * 100)}%"
    detail = f"{stored_words:,} of {html.words:,} words stored ({shown})"
    if share < MIN_STORED_SHARE:
        return result(SectionStatus.PARTIAL, detail, f"{shown} PART")
    return result(SectionStatus.STORED, detail, shown)


def check_sections(html: Mapping[str, HtmlSection], stored_text_by_label: Mapping[str, str]) -> List[CheckResult]:
    """One check per required item, in REQUIRED_ITEMS order; stored text is keyed by chunk label ("Item 1A")."""
    stored_words: Dict[str, int] = {label: len(words(text)) for label, text in stored_text_by_label.items()}
    return [grade_item(item, html.get(item), stored_words.get(f"Item {item}", 0)) for item in REQUIRED_ITEMS]
