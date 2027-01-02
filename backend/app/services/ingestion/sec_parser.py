import re
import os
import html
import logging
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Dict, Any, Iterator, List, Optional, Sequence, Tuple, Union
from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

from app.services.ingestion import item_pages
from app.services.ingestion.item_pages import first_use_only, page_number
from app.services.ingestion.ixbrl_facts import FilingFacts, body_facts, header_facts, line_names
from app.services.ingestion.statement_tags import StatementTag, is_complete, marker_count, statement_tag, table_concepts
from app.services.ingestion.table_grid import compact_grid

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

logger = logging.getLogger("finance_agent.ingestion.sec_parser")

# Item numbers defined by Form 10-K / 10-Q (Regulation S-K order). Anything else after "Item"
# ("Item 5.02", "Item 99") is a cross-reference or an exhibit entry, never a section heading.
SECTION_ITEM_ORDER = [
    "1", "1A", "1B", "1C", "2", "3", "4", "5", "6", "7", "7A", "8",
    "9", "9A", "9B", "9C", "10", "11", "12", "13", "14", "15", "16",
]

# Form 10-K Part each item belongs to.
TEN_K_PART_ITEMS: Dict[str, Tuple[str, ...]] = {
    "PART I": ("1", "1A", "1B", "1C", "2", "3", "4"),
    "PART II": ("5", "6", "7", "7A", "8", "9", "9A", "9B", "9C"),
    "PART III": ("10", "11", "12", "13", "14"),
    "PART IV": ("15", "16"),
}
ITEM_PART: Dict[str, str] = {f"Item {number}": part for part, numbers in TEN_K_PART_ITEMS.items() for number in numbers}

# Sections every complete filing of the form must carry; a parse missing any is flagged.
CORE_SECTIONS = {
    "10-K": ("Item 1", "Item 1A", "Item 7", "Item 8"),
    "10-Q": ("Item 1", "Item 2"),
}

# Items placed from the filing's own index (item_pages) when it has no heading for them: the items the agents read.
INDEX_PLACED_ITEMS = ("1", "1A", "3", "7", "7A", "8")

# Headings are short; a longer block opening with "Item 7" is prose that cites the item.
HEADING_MAX_CHARS = 200

# "Item 1A. Risk Factors", "ITEM 7 — MD&A", "Item 1A:" and combined "Items 1 and 2. Business and
# Properties" (labelled with the first item). The letter suffix may be split off by markup
# ("Item 1 A."), but never swallows the title's first letter ("Item 1 Business").
ITEM_HEADING_PATTERN = re.compile(
    r"^ITEMS?\s*(\d{1,2}(?:\s?[A-C](?![A-Z]))?)"
    r"(?:\s*(?:,|and|&|to|through|-|–|—)\s*\d{1,2}(?:[A-C](?![A-Z]))?)*"
    r"\s*[.:\-–—]?\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)

PART_HEADING_PATTERN = re.compile(
    r"^PART\s+(IV|I{1,3})\b\s*[.:\-–—]?\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)

# A heading title ending in a page number is a table-of-contents entry ("Risk Factors 6").
# A table-of-contents or cross-reference entry ends with its page(s): "6", "24-31", "4-7, 9-10, 71-73".
_TOC_PAGE_SUFFIX = re.compile(r"\s(?:F-)?\d{1,3}(?:\s*[-–]\s*\d{1,3})?(?:\s*,\s*(?:F-)?\d{1,3}(?:\s*[-–]\s*\d{1,3})?)*$")
# Text that may sit between table-of-contents entries without being section content.
_TOC_FILLER = re.compile(r"^(?:page|table\s+of\s+contents|index)?\s*(?:F-)?(?:\d{1,3}|[ivxl]{1,6})?$", re.IGNORECASE)

# Elements that start a new block of text; any other tag is inline formatting.
_BLOCK_TAGS = [
    "div", "p", "table", "section", "article", "ul", "ol", "li", "dl", "dt", "dd", "blockquote",
    "center", "pre", "header", "footer", "main", "aside", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
]


def is_heading_title(title: str) -> bool:
    """True when the text after "Item N" reads as a section title rather than a cross-reference.

    Real titles start with a capital ("Business", "RISK FACTORS", "[Reserved]"); cross-references
    continue the sentence in lower case ("Item 8 of Part II", "Item 15 of this Annual Report").
    An empty title is a heading whose title sits in the next element.
    """
    title = (title or "").strip()
    if not title:
        return True
    lead = title.lstrip("\"'“‘([ ")[:1]
    return lead.isalpha() and lead.isupper()


def classify_heading(text: str) -> Optional[Tuple[str, str, str]]:
    """Classifies a short block as a section heading.

    Returns ("part", "PART II", title), ("item", "Item 1A", title) or None. Table-of-contents entries
    (title ending in a page number), cross-references and unknown item numbers return None.
    """
    text = " ".join((text or "").split())
    if not text or len(text) > HEADING_MAX_CHARS:
        return None

    part_match = PART_HEADING_PATTERN.match(text)
    if part_match:
        title = part_match.group(2).strip()
        if not is_heading_title(title) or _TOC_PAGE_SUFFIX.search(title):
            return None
        return "part", f"PART {part_match.group(1).upper()}", title

    item_match = ITEM_HEADING_PATTERN.match(text)
    if not item_match:
        return None
    number = re.sub(r"\s+", "", item_match.group(1)).upper()
    title = item_match.group(2).strip(" .:-–—")
    if number not in SECTION_ITEM_ORDER or not is_heading_title(title) or _TOC_PAGE_SUFFIX.search(title):
        return None
    return "item", f"Item {number}", title


def missing_core_sections(filing_type: str, sections: Sequence["ParsedSection"]) -> List[str]:
    """Core items of the form that the parse never located (empty for forms without a core list)."""
    expected = CORE_SECTIONS.get((filing_type or "").upper(), ())
    found = {section.item for section in sections}
    return [item for item in expected if item not in found]


class FilingMetadataError(ValueError):
    """The filing does not identify itself (ticker, registrant, form or fiscal year)."""


class SECFilingMetadata:
    def __init__(
        self,
        ticker: str,
        company_name: str,
        filing_type: str,
        fiscal_year: int,
        period_end_date: Optional[str] = None,
        cik: Optional[str] = None,
        source_filename: str = "",
    ):
        self.ticker = ticker
        self.company_name = company_name
        self.filing_type = filing_type
        self.fiscal_year = fiscal_year
        self.period_end_date = period_end_date
        self.cik = cik
        self.source_filename = source_filename
        self.sections_located_by = "headings"  # "index" when items were placed from the filing's own index (item_pages)
        self.facts: Optional[FilingFacts] = None  # every iXBRL-tagged number (ixbrl_facts), set by parse()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "filing_type": self.filing_type,
            "fiscal_year": self.fiscal_year,
            "period_end_date": self.period_end_date,
            "cik": self.cik,
            "source_filename": self.source_filename,
        }


class ParsedBlock:
    """Represents a discrete semantic block: either narrative text or a financial table."""
    def __init__(
        self,
        block_type: str,  # 'text' or 'table'
        content: str,     # Markdown string or cleaned text
        raw_text: str = "",
        table_title: Optional[str] = None,
        table_data: Optional[List[List[str]]] = None,
        summary: Optional[str] = None,
        statement: Optional[StatementTag] = None,
        table_indices: Optional[List[int]] = None,
    ):
        self.block_type = block_type
        self.content = content
        self.raw_text = raw_text or content
        self.table_title = table_title
        self.table_data = table_data or []
        self.summary = summary
        self.statement = statement or StatementTag("none", 0)  # which primary statement the table is (statement_tags)
        # positions of its HTML table(s) in the parsed filing (two when a statement split by a page break was joined);
        # the tagged facts (ixbrl_facts) carry the same positions, which links each fact to its table chunk
        self.table_indices = table_indices or []


class ParsedSection:
    def __init__(
        self,
        part: Optional[str],
        item: Optional[str],
        title: str,
        blocks: Optional[List[ParsedBlock]] = None,
        heading: str = "",
    ):
        self.part = part
        self.item = item
        self.title = title
        self.blocks = blocks or []
        self.heading = heading  # the item heading as printed ("Item 7A. Quantitative and ..."); "" for other sections


@dataclass
class _Event:
    """One unit of the filing in reading order: a text block, a table, or a PART / Item heading."""
    kind: str  # 'text', 'table', 'part' or 'item'
    text: str = ""
    label: Optional[str] = None
    title: str = ""
    table: Optional[Tuple[str, List[List[str]], Optional[str], str]] = field(default=None, repr=False)
    statement: Optional[StatementTag] = None  # for a table: which primary statement it is
    concepts: List[str] = field(default_factory=list, repr=False)  # for a table: the iXBRL concepts of its numbers
    table_indices: Tuple[int, ...] = ()  # for a table: positions of its HTML table(s) among the filing's tables
    page: Optional[int] = None  # the number its printed page's footer shows
    placed_item: Optional[str] = None  # the item the filing's own index places it in (item_pages), when used


_MONTH_ABBREVIATIONS = {"sept": "sep"}
_DATE_FORMATS = ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%m/%d/%Y")


# A CSS page break: the filing's printed pages, whose footer numbers the filing's own index refers to (item_pages).
_PAGE_BREAK_STYLE = re.compile(r"page-break-(after|before)\s*:\s*always", re.IGNORECASE)
PAGE_BREAK = object()  # yielded by _iter_blocks between two printed pages

# Between two halves of a statement split by a page break: at most this many page-furniture events (a page number,
# a running header, a page-footer table), each this short.
PAGE_FURNITURE_MAX_EVENTS = 3
PAGE_FURNITURE_MAX_WORDS = 12

# Annual reports: their fiscal year is the year the period ends in. Quarterly reports keep the filer's tag, because a
# first quarter often ends in the calendar year before its fiscal year.
ANNUAL_FORMS = ("10-K", "10-K/A", "20-F", "40-F")
# A 52/53-week year ending on or before this day of January ran almost entirely in the year before.
EARLY_JANUARY_LAST_DAY = 7


def fiscal_year_of_period_end(period_end_date: str) -> int:
    """The fiscal year of an annual period ending on this ISO date (January 1-7 counts as the year before)."""
    end = date.fromisoformat(period_end_date)
    return end.year - 1 if end.month == 1 and end.day <= EARLY_JANUARY_LAST_DAY else end.year


def _parse_filing_date(value: Optional[str]) -> Optional[str]:
    """Normalizes a cover-page date ("September 27, 2025", "Sept. 27, 2025", "2025-09-27") to ISO."""
    if not value:
        return None
    cleaned = re.sub(r"\s+,", ",", " ".join(value.replace(".", " ").split()))
    first, _, rest = cleaned.partition(" ")
    cleaned = f"{_MONTH_ABBREVIATIONS.get(first.lower(), first)} {rest}".strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return None


_IX_FACT_TAG = re.compile(r"<(/?)ix:non(?:numeric|fraction)\b[^>]*?(/?)>", re.IGNORECASE)


def _dei_fact(html_content: str, name: str) -> Optional[str]:
    """Text of the first iXBRL `dei:<name>` fact, including facts nested inside it."""
    start = re.search(rf'<ix:non(?:numeric|fraction)\b[^>]*\bname="dei:{name}"[^>]*>', html_content, re.IGNORECASE)
    if not start:
        return None
    depth = 1
    for tag in _IX_FACT_TAG.finditer(html_content, start.end()):
        if tag.group(2):  # self-closing
            continue
        depth += -1 if tag.group(1) else 1
        if depth == 0:
            inner = re.sub(r"<[^>]+>", " ", html_content[start.end():tag.start()])
            value = " ".join(html.unescape(inner).split())
            return value or None
    return None


def _cover_lines(html_content: str) -> List[str]:
    """Visible cover-page lines (markup and the hidden iXBRL header removed)."""
    visible = re.sub(r"<ix:header>.*?</ix:header>", " ", html_content, flags=re.DOTALL | re.IGNORECASE)
    visible = re.sub(r"<(?:/?(?:div|p|tr|br|table|li|h\d)\b)[^>]*>", "\n", visible, flags=re.IGNORECASE)
    visible = html.unescape(re.sub(r"<[^>]+>", " ", visible))
    return [line for line in (" ".join(raw.split()) for raw in visible.splitlines()) if line]


class SECParser:
    """Parser for SEC iXBRL/HTML 10-K & 10-Q filings."""

    def __init__(self, parser_engine: str = "html.parser"):
        # Prefer lxml if installed, else fallback to html.parser
        try:
            import lxml  # noqa: F401
            self.parser_engine = "lxml"
        except ImportError:
            self.parser_engine = "html.parser"
        self._table_positions: Dict[int, int] = {}  # id(table tag) -> position among the parsed filing's tables

    def extract_metadata(self, html_content: str, filename: str) -> SECFilingMetadata:
        """Extracts filing identity from the iXBRL dei facts, then the cover page, then the EDGAR
        file name (`<ticker>-<yyyymmdd>.htm`). Raises FilingMetadataError when the ticker, registrant,
        form type or fiscal year cannot be derived from the filing itself."""
        head_sample = html_content[:1_000_000]
        basename = os.path.basename(filename)
        name_match = re.match(r"^([a-z]{1,5})-(\d{8})\b", basename.lower())
        cover: Optional[List[str]] = None

        def cover_lines() -> List[str]:
            nonlocal cover
            if cover is None:
                cover = _cover_lines(head_sample)
            return cover

        cik = _dei_fact(head_sample, "EntityCentralIndexKey")

        ticker = (_dei_fact(head_sample, "TradingSymbol") or "").split(" ")[0].upper() or None
        if not ticker and name_match:
            ticker = name_match.group(1).upper()
            logger.warning(f"{basename}: no dei:TradingSymbol; ticker {ticker} taken from the EDGAR file name.")
        if not ticker:
            raise FilingMetadataError(f"{basename}: cannot determine the ticker (no dei:TradingSymbol, file name not <ticker>-<yyyymmdd>.htm).")

        company_name = _dei_fact(head_sample, "EntityRegistrantName")
        if not company_name:
            lines = cover_lines()
            anchor = next((i for i, line in enumerate(lines) if re.search(r"exact\s+name\s+of\s+registrant", line, re.IGNORECASE)), None)
            if anchor:
                company_name = lines[anchor - 1]
                logger.warning(f"{basename}: no dei:EntityRegistrantName; registrant '{company_name}' read from the cover page.")
        if not company_name:
            raise FilingMetadataError(f"{basename}: cannot determine the registrant name (no dei:EntityRegistrantName or cover-page name).")

        filing_type = _dei_fact(head_sample, "DocumentType")
        if not filing_type:
            form_match = next((m for m in (re.search(r"\bFORM\s+(10-K(?:/A)?|10-Q(?:/A)?|20-F|40-F)\b", line, re.IGNORECASE) for line in cover_lines()[:80]) if m), None)
            if form_match:
                filing_type = form_match.group(1).upper()
                logger.warning(f"{basename}: no dei:DocumentType; form {filing_type} read from the cover page.")
        if not filing_type:
            raise FilingMetadataError(f"{basename}: cannot determine the form type (no dei:DocumentType or cover-page FORM line).")

        period_end_date = _parse_filing_date(_dei_fact(head_sample, "DocumentPeriodEndDate"))
        if not period_end_date:
            ended = next((m for m in (re.search(r"(?:fiscal\s+year|quarterly\s+period|period)\s+ended:?\s+([A-Za-z]{3,9}\.?\s+\d{1,2}\s*,\s*\d{4})", line, re.IGNORECASE) for line in cover_lines()[:80]) if m), None)
            period_end_date = _parse_filing_date(ended.group(1)) if ended else None
        if not period_end_date and name_match:
            stamp = name_match.group(2)
            period_end_date = _parse_filing_date(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
        if not period_end_date:
            logger.warning(f"{basename}: period end date not found in dei facts, cover page or file name.")

        fiscal_year_text = _dei_fact(head_sample, "DocumentFiscalYearFocus") or ""
        tagged_year = int(fiscal_year_text) if re.fullmatch(r"(?:19|20)\d{2}", fiscal_year_text) else None
        fiscal_year = tagged_year
        if filing_type in ANNUAL_FORMS and period_end_date:
            # An annual report belongs to the year its period ends in, whatever the filer tags: a wrong tag would put
            # two different 10-Ks under one fiscal year.
            fiscal_year = fiscal_year_of_period_end(period_end_date)
            if tagged_year is None:
                logger.warning(f"{basename}: no dei:DocumentFiscalYearFocus; FY{fiscal_year} from the period end date {period_end_date}.")
            elif tagged_year != fiscal_year:
                logger.warning(f"{basename}: the filing tags fiscal year {tagged_year} but its period ends {period_end_date}; stored as FY{fiscal_year}.")
        elif fiscal_year is None and period_end_date:
            fiscal_year = int(period_end_date[:4])
            logger.warning(f"{basename}: no dei:DocumentFiscalYearFocus; fiscal year {fiscal_year} taken from the period end date {period_end_date}.")
        if fiscal_year is None:
            raise FilingMetadataError(f"{basename}: cannot determine the fiscal year (no dei:DocumentFiscalYearFocus or period end date).")
        if period_end_date is None:
            logger.warning(f"{basename}: no period end date; fiscal year {fiscal_year} taken from dei:DocumentFiscalYearFocus.")

        return SECFilingMetadata(
            ticker=ticker,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            period_end_date=period_end_date,
            cik=cik,
            source_filename=os.path.basename(filename),
        )

    def is_spacer_table(self, table: Tag) -> bool:
        """Determines if a table is a purely decorative spacer (1-row line divider)."""
        rows = table.find_all("tr")
        if not rows:
            return True
        if len(rows) == 1:
            text = table.get_text(strip=True)
            if not text or len(text) < 3:
                return True
        # Check style for min-height or tiny dividers
        style = table.get("style", "").lower()
        if "height:1pt" in style or "height:2pt" in style or "height:3pt" in style:
            text = table.get_text(strip=True)
            if not text:
                return True
        return False

    def table_to_markdown(self, table: Tag) -> Tuple[str, List[List[str]], Optional[str]]:
        """The table as markdown: its compact grid (every cell's printed text in its own column, `table_grid`),
        the grid itself, and its title when the first row is a single cell."""
        grid = compact_grid(table)
        if not grid:
            return "", [], None
        # A one-column table is a formatted paragraph.
        if len(grid[0]) <= 1:
            return "\n".join(" ".join(r) for r in grid if r), grid, None

        table_title = None
        start_row = 0
        if len(grid) > 1 and sum(1 for c in grid[0] if c.strip()) == 1:
            table_title = next(c for c in grid[0] if c.strip())
            start_row = 1

        md_lines = []
        if table_title:
            md_lines.append(f"### {table_title}\n")
        md_lines.append("| " + " | ".join(grid[start_row]) + " |")
        md_lines.append("| " + " | ".join([":---"] * len(grid[0])) + " |")
        for r in grid[start_row + 1:]:
            md_lines.append("| " + " | ".join(r) + " |")
        return "\n".join(md_lines), grid, table_title

    def generate_table_summary(
        self,
        table_title: Optional[str],
        grid: List[List[str]],
        metadata: SECFilingMetadata,
        item_context: str = "",
    ) -> str:
        """Generates a concise linearized description ('The Search Face') for vector embedding."""
        company = metadata.company_name
        year = metadata.fiscal_year
        title = table_title or "Financial Data Table"

        summary_parts = [
            f"{company} Form 10-K ({year}) - {item_context} - {title}:",
        ]

        # Extract up to 10 prominent metrics from rows
        for row in grid[1:12]:
            non_empty = [c for c in row if c.strip()]
            if len(non_empty) >= 2:
                metric_name = non_empty[0]
                values = non_empty[1:]
                # Format: "iPhone: $209,586 (2025), $201,183 (2024)"
                summary_parts.append(f"- {metric_name}: {', '.join(values[:4])}")

        return "\n".join(summary_parts)

    def parse(self, file_path: str) -> Tuple[SECFilingMetadata, List[ParsedSection]]:
        """Parses the entire SEC HTML file into structured sections and typed blocks."""
        logger.info(f"Reading file: {file_path}")
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            html_content = f.read()

        metadata = self.extract_metadata(html_content, file_path)
        logger.info(f"Extracted metadata: {metadata.to_dict()}")

        # Remove <ix:header> section to eliminate 2500+ lines of XBRL taxonomy
        cleaned_html = re.sub(
            r"<ix:header>.*?</ix:header>",
            "",
            html_content,
            flags=re.DOTALL | re.IGNORECASE,
        )

        soup = BeautifulSoup(cleaned_html, self.parser_engine)

        # Drop script and style elements
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()

        # Every tagged number, read from this same tree so each fact's table position matches the table events'
        contexts, units, hidden = header_facts(html_content)
        metadata.facts = FilingFacts(contexts, units, hidden + body_facts(soup), line_names(html_content))
        self._table_positions = {id(table): index for index, table in enumerate(soup.find_all("table"))}

        body = soup.find("body") or soup
        events = self._number_pages(self._collect_events(body))
        self._attach_split_titles(events)
        self._demote_toc_headings(events)
        events = self._join_split_statements(events)
        metadata.sections_located_by = self._place_items_from_index(events)
        sections = self._assemble_sections(events, metadata)

        logger.info(f"Parsed {len(sections)} sections from {file_path}")
        missing = missing_core_sections(metadata.filing_type, sections)
        if missing:
            logger.warning(
                f"{metadata.ticker} {metadata.filing_type} FY{metadata.fiscal_year}: section headings not found for "
                f"{', '.join(missing)}; retrieval for these sections will fall back to whole-filing search."
            )
        return metadata, sections

    def _iter_blocks(self, container: Tag) -> Iterator[Union[Tag, str, object]]:
        """Yields the filing's leaf blocks in reading order: tables, block elements holding only inline
        content, and runs of loose inline text (as strings). Wrappers (a page div, an iXBRL text block)
        are descended into, so text sitting next to a table and headings nested inside wrappers are
        never lost."""
        inline_run: List[str] = []

        def flush_run() -> Iterator[str]:
            text = " ".join(" ".join(inline_run).split())
            inline_run.clear()
            if text:
                yield text

        for child in container.children:
            if isinstance(child, NavigableString):
                if child.__class__ is NavigableString:  # skip comments / CDATA / doctype
                    inline_run.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            page_break = _PAGE_BREAK_STYLE.search(child.get("style") or "")
            if page_break and page_break.group(1).lower() == "before":
                yield from flush_run()
                yield PAGE_BREAK
            if child.name == "table":
                yield from flush_run()
                yield child
            elif child.find(_BLOCK_TAGS) is not None:
                yield from flush_run()
                yield from self._iter_blocks(child)
            elif child.name in _BLOCK_TAGS:
                yield from flush_run()
                yield child
            else:
                inline_run.append(child.get_text(" ", strip=True))
            if page_break and page_break.group(1).lower() == "after":
                yield from flush_run()
                yield PAGE_BREAK
        yield from flush_run()

    def _table_event(self, tbl: Tag) -> Optional[_Event]:
        """A heading laid out as a table ("| Item 1A. | Risk Factors |") becomes a heading event;
        any other non-spacer table becomes a table event."""
        if self.is_spacer_table(tbl):
            return None
        cell_text = " ".join(
            " ".join(cell.get_text(" ", strip=True).split()) for cell in tbl.find_all(["td", "th"])
        )
        heading = classify_heading(cell_text)
        if heading:
            kind, label, title = heading
            return _Event(kind=kind, text=cell_text, label=label, title=title)

        md_table, grid, title = self.table_to_markdown(tbl)
        if not md_table or not grid:
            return None
        concepts = table_concepts(tbl)
        position = self._table_positions.get(id(tbl))
        return _Event(kind="table", table=(md_table, grid, title, tbl.get_text(" ", strip=True)),
                      statement=statement_tag(concepts), concepts=concepts,
                      table_indices=() if position is None else (position,))

    def _collect_events(self, body: Tag) -> List[_Event]:
        events: List[_Event] = []
        for block in self._iter_blocks(body):
            if block is PAGE_BREAK:
                events.append(_Event(kind="page"))
                continue
            if isinstance(block, Tag) and block.name == "table":
                event = self._table_event(block)
                if event:
                    events.append(event)
                continue

            text = " ".join((block if isinstance(block, str) else block.get_text(" ", strip=True)).split())
            if not text:
                continue
            heading = classify_heading(text)
            if heading is None:
                events.append(_Event(kind="text", text=text))
                continue
            kind, label, title = heading
            nested = classify_heading(title) if kind == "part" else None
            if nested and nested[0] == "item":
                # "PART III ITEM 10. DIRECTORS ..." in one element opens both the part and the item.
                events.append(_Event(kind="part", text=text, label=label, title=""))
                events.append(_Event(kind="item", text=title, label=nested[1], title=nested[2]))
            else:
                events.append(_Event(kind=kind, text=text, label=label, title=title))
        return events

    @staticmethod
    def _attach_split_titles(events: List[_Event]) -> None:
        """Joins headings split across elements ("Item 1A." then "Risk Factors") into one heading."""
        i = 0
        while i < len(events) - 1:
            event, following = events[i], events[i + 1]
            if (
                event.kind == "item"
                and not event.title
                and following.kind == "text"
                and len(following.text) <= HEADING_MAX_CHARS // 2
                and is_heading_title(following.text)
                and not following.text.endswith((".", ";", ":"))
                and not _TOC_PAGE_SUFFIX.search(following.text)
            ):
                event.title = following.text
                event.text = f"{event.text} {following.text}"
                del events[i + 1]
            i += 1

    @staticmethod
    def _demote_toc_headings(events: List[_Event]) -> None:
        """Turns table-of-contents entries back into plain text.

        Headings separated only by page numbers or PART labels form a run. A heading in a run is a
        TOC entry when its item is headed again later in the filing (the real section follows), and
        a whole run is a TOC when it lists items from three or more Parts: real empty sections
        ("Item 6. [Reserved]", Part III items incorporated by reference) never span the document.
        """
        last_seen: Dict[str, int] = {}
        for idx, event in enumerate(events):
            if event.kind == "item":
                last_seen[event.label] = idx

        heading_idx = [idx for idx, event in enumerate(events) if event.kind == "item"]
        runs: List[List[int]] = []
        for pos, idx in enumerate(heading_idx):
            if pos and all(
                e.kind == "part" or (e.kind == "text" and _TOC_FILLER.match(e.text))
                for e in events[heading_idx[pos - 1] + 1:idx]
            ):
                runs[-1].append(idx)
            else:
                runs.append([idx])

        demote: List[int] = []
        for run in runs:
            parts = {ITEM_PART.get(events[idx].label) for idx in run}
            if len(parts - {None}) >= 3:
                demote.extend(run)
            else:
                demote.extend(idx for idx in run[:-1] if last_seen[events[idx].label] > idx)
        for idx in demote:
            events[idx].kind, events[idx].label, events[idx].title = "text", None, ""

    @staticmethod
    def _is_page_furniture(event: _Event) -> bool:
        """A page number, running header or page-footer table printed between two halves of a statement."""
        if event.kind == "text":
            return len(event.text.split()) <= PAGE_FURNITURE_MAX_WORDS
        if event.kind == "table":
            _, grid, _, raw_text = event.table
            return not event.concepts and len(grid) <= 2 and len(raw_text.split()) <= PAGE_FURNITURE_MAX_WORDS
        return False

    @classmethod
    def _join_split_statements(cls, events: List[_Event]) -> List[_Event]:
        """A statement printed over a page break (two HTML tables, page furniture between) becomes one table event.

        Two tables join only when both are pieces of the same statement: the first already carries some of the
        statement's concepts without being complete (a cash flow without its financing section, an assets page),
        the second adds concepts of that statement and is not complete on its own either. So a complete statement
        never absorbs the table after it, and a table that is no statement (a page-footer table, the equity
        statement) never absorbs the statement after it."""
        out: List[_Event] = []
        i = 0
        while i < len(events):
            event = events[i]
            i += 1
            if event.kind != "table":
                out.append(event)
                continue
            while True:
                j = i
                while j < len(events) and j - i < PAGE_FURNITURE_MAX_EVENTS and cls._is_page_furniture(events[j]):
                    j += 1
                if j >= len(events) or events[j].kind != "table" or not cls._continues(event, events[j]):
                    break
                event = cls._joined(event, events[j])
                i = j + 1
            out.append(event)
        return out

    @staticmethod
    def _continues(first: _Event, second: _Event) -> bool:
        joined = statement_tag(first.concepts + second.concepts)
        return (
            joined.kind != "none"
            and first.statement.kind in ("none", joined.kind)
            and second.statement.kind in ("none", joined.kind)
            and marker_count(first.concepts, joined.kind) > 0
            and not is_complete(first.concepts, joined.kind)
            and not is_complete(second.concepts, joined.kind)
            and marker_count(first.concepts + second.concepts, joined.kind) > marker_count(first.concepts, joined.kind)
        )

    @staticmethod
    def _joined(first: _Event, second: _Event) -> _Event:
        md1, grid1, title1, raw1 = first.table
        md2, grid2, title2, raw2 = second.table
        concepts = first.concepts + [c for c in second.concepts if c not in first.concepts]
        return _Event(kind="table", table=(f"{md1}\n\n{md2}", grid1 + grid2, title1 or title2, f"{raw1} {raw2}"),
                      statement=statement_tag(concepts), concepts=concepts, page=first.page,
                      table_indices=first.table_indices + second.table_indices)

    @staticmethod
    def _number_pages(events: List[_Event]) -> List[_Event]:
        """Gives every event the number its printed page shows and drops the page-break markers."""
        pages: List[List[_Event]] = [[]]
        for event in events:
            if event.kind == "page":
                pages.append([])
            else:
                pages[-1].append(event)
        numbers = first_use_only([page_number([e.table[3] if e.kind == "table" else e.text for e in page]) for page in pages])
        out: List[_Event] = []
        for page, number in zip(pages, numbers):
            for event in page:
                event.page = number
            out += page
        return out

    @staticmethod
    def _index_lines(event: _Event) -> List[str]:
        """The event as index lines: a table gives one line per row (a cross-reference index is a table)."""
        if event.kind == "table":
            return [" ".join(cell for cell in row if cell) for row in event.table[1]]
        return [event.text]

    @classmethod
    def _place_items_from_index(cls, events: List[_Event]) -> str:
        """Places events from the filing's own index (item_pages) when it prints no usable "Item N" heading: a
        required item with no heading, or an item whose body only points to a named index. Returns how the items
        were located: "index" when any event was placed so, else "headings"."""
        found = {e.label for e in events if e.kind == "item"}
        missing = [item for item in INDEX_PLACED_ITEMS if f"Item {item}" not in found]
        pointers: Dict[str, str] = {}
        titled: Dict[str, Tuple[item_pages.Pointer, int]] = {}  # item -> (pointer to quoted sections, its heading)
        for k, event in enumerate(events):
            if event.kind != "item":
                continue
            body = []
            for following in events[k + 1:]:
                if following.kind in ("item", "part"):
                    break
                body.append(following.text if following.kind == "text" else "")
            text = " ".join(body)
            if len(text.split()) > item_pages.POINTER_MAX_WORDS:
                continue
            item = event.label.replace("Item ", "")
            match = item_pages.POINTER_TO_INDEX.search(text)
            if match:
                pointers[item] = match.group(1)
            elif (pointer := item_pages.read_pointer(item, text)) is not None:
                titled[item] = (pointer, k)
        if not missing and not pointers and not titled:
            return "headings"

        lines = [(text, e.page) for e in events for text in cls._index_lines(e)]
        units = [((e.table[2] or "") if e.kind == "table" else e.text, e.page) for e in events]
        ranges, titles = item_pages.cross_reference(lines)
        for name in set(pointers.values()):
            ranges.update(item_pages.named_index(lines, name, [i for i, n in pointers.items() if n == name]))
        # Every item the index lists that has no heading of its own is placed (so a neighbour sharing a page with a
        # required item takes its own text); items with a real heading keep it.
        ranges = {item: r for item, r in ranges.items() if f"Item {item}" not in found or item in pointers}

        # Items pointing to a quoted section printed after the numbered items (item_pages, modes A, B and C).
        range_titles: Dict[Tuple[str, int], str] = {}
        spans: List[Tuple[int, str]] = []
        claimed: set = set()
        statement_pages = {e.page for e in events if e.kind == "table" and e.page is not None
                           and e.statement.kind in ("income_statement", "balance_sheet")}
        order = list(item_pages.ITEM_TITLES)
        for item in sorted(titled, key=lambda i: order.index(i) if i in order else len(order)):
            pointer, at = titled[item]
            part_ranges, starts = item_pages.part_ranges(pointer, lines) if pointer.part else ([], {})
            if part_ranges:
                ranges[item] = part_ranges
                range_titles.update({(item, page): title for page, title in starts.items()})
                continue
            headings = [k for k in (item_pages.titled_heading(units, t, at, claimed) for t in pointer.titles) if k is not None]
            if headings:
                claimed.update(headings)
                spans += [(k, item) for k in headings]
            elif pointer.statements:
                k = item_pages.statements_start(units, statement_pages, at)
                if k is not None:
                    spans.append((k, item))
        if not ranges and not spans:
            return "headings"

        placed = 0
        if ranges:
            for event, owner in zip(events, item_pages.owners(units, ranges, titles, range_titles)):
                if owner is not None and event.kind in ("text", "table"):
                    event.placed_item = f"Item {owner}"
                    placed += 1
        spans.sort()
        for n, (start, item) in enumerate(spans):
            stop = spans[n + 1][0] if n + 1 < len(spans) else len(events)
            for event in events[start:stop]:
                if event.kind == "item":
                    break  # an "Item N" heading ends the section
                if event.kind in ("text", "table"):
                    event.placed_item = f"Item {item}"
                    placed += 1
        return "index" if placed else "headings"

    def _assemble_sections(self, events: Sequence[_Event], metadata: SECFilingMetadata) -> List[ParsedSection]:
        sections: List[ParsedSection] = []
        current_part: Optional[str] = None
        current_item: Optional[str] = "Cover Page"
        current_title: str = "Document Overview"
        current_heading: str = ""
        current_blocks: List[ParsedBlock] = []

        def flush_section():
            nonlocal current_blocks
            if current_blocks:
                sections.append(
                    ParsedSection(
                        part=current_part,
                        item=current_item,
                        title=current_title,
                        blocks=current_blocks,
                        heading=current_heading,
                    )
                )
                current_blocks = []

        outside = (current_item, current_title, current_heading)  # text no heading and no index range claims
        flow: Tuple[Optional[str], str, str] = outside  # set by the headings
        for event in events:
            # An event the filing's own index places in an item goes there. The heading flow ends with it: text no
            # range covers after placed content is outside the items, not the last heading's item reopened (its
            # heading line stored again); the next heading starts a flow again.
            wanted = flow
            if event.placed_item:
                wanted = (event.placed_item, item_pages.ITEM_TITLES.get(event.placed_item.replace("Item ", ""), ""), "")
                flow = outside
            if event.kind in ("text", "table") and wanted[0] != current_item:
                flush_section()
                current_item, current_title, current_heading = wanted
            if event.kind == "part":
                flush_section()
                current_part = event.label
                current_title = f"{current_part} Overview"
                current_heading = ""
                flow = (flow[0], current_title, current_heading)
            elif event.kind == "item":
                flush_section()
                current_item = event.label
                current_title = event.title or event.label
                printed = " ".join(event.text.split())
                current_heading = printed if not event.title or event.title.lower() in printed.lower() else f"{printed} {event.title}"
                flow = (current_item, current_title, current_heading)
            elif event.kind == "table":
                md_table, grid, title, raw_text = event.table
                item_label = f"{current_item} ({current_title})" if current_item else ""
                current_blocks.append(
                    ParsedBlock(
                        block_type="table",
                        content=md_table,
                        raw_text=raw_text,
                        table_title=title,
                        table_data=grid,
                        summary=self.generate_table_summary(title, grid, metadata, item_label),
                        statement=event.statement,
                        table_indices=list(event.table_indices),
                    )
                )
            else:
                current_blocks.append(ParsedBlock(block_type="text", content=event.text))

        flush_section()
        return sections
