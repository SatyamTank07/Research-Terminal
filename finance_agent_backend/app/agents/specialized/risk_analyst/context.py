"""Item 1A for the Risk Analyst: locate it, recognise a filing that provides none, pick the prior-year filing,
search the filing per risk vector when Item 1A cannot be located, note how the section was read, and read the pending
legal matters."""

import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

from app.agents.shared.filing.narrative_search import NarrativeChunkResult, retrieve_10k_narrative
from app.agents.shared.filing.sections import locate_section_chunks
from app.agents.specialized.risk_analyst.modules.legal_proceedings import LegalProceedings, gather_legal_proceedings

logger = logging.getLogger("finance_agent.agents.risk_analyst")

RISK_SECTION_ITEM = "Item 1A"
LEGAL_SECTION_ITEM = "Item 3"
STATEMENT_NOTE_ITEMS = ("Item 8", "Item 15")
NOT_PROVIDED_MAX_CHARS = 2_500
FALLBACK_RESULTS_PER_QUERY = 6
FALLBACK_QUERIES = (
    "customer concentration revenue share major customers distributors",
    "supplier dependence sole source manufacturing capacity facilities",
    "competition competitors pricing pressure substitute products market share",
    "demand fluctuations inventory purchase commitments product transitions",
    "government regulation export controls licensing legal proceedings investigations",
    "international operations tariffs trade restrictions foreign currency geopolitical",
    "cybersecurity data privacy intellectual property technology change",
    "indebtedness liquidity capital requirements taxation impairment",
)

_NOT_PROVIDED = re.compile(
    r"not\s+applicable|smaller\s+reporting\s+compan|not\s+required\s+to\s+(?:provide|include)|\bomitted\b",
    re.IGNORECASE,
)


def section_not_provided(chunks: Sequence[NarrativeChunkResult]) -> bool:
    """True when a located section is a short statement that no disclosure is provided
    (e.g. "Not applicable" or the smaller-reporting-company exemption)."""
    text = " ".join(c.content for c in chunks).strip()
    if not text:
        return True
    return len(text) <= NOT_PROVIDED_MAX_CHARS and bool(_NOT_PROVIDED.search(text))


def resolve_prior_year(fiscal_year: int, available_fiscal_years: Optional[List[int]]) -> Optional[int]:
    """The latest filed year before `fiscal_year`; the year before when the filed years are unknown."""
    if available_fiscal_years is None:
        return fiscal_year - 1
    prior = [y for y in available_fiscal_years if y < fiscal_year]
    return max(prior) if prior else None


def locate_item1a(ticker: str, fiscal_year: int) -> Tuple[List[NarrativeChunkResult], str]:
    """Item 1A chunks and how they were found; a lookup failure reads as "not_found"."""
    try:
        return locate_section_chunks(ticker, fiscal_year, RISK_SECTION_ITEM)
    except Exception as e:
        logger.warning(f"Item 1A pre-fetch failed for {ticker} FY{fiscal_year}: {e}")
        return [], "not_found"


def retrieve_risk_passages(ticker: str, fiscal_year: int) -> List[NarrativeChunkResult]:
    """Item 1A could not be located: one hybrid search per risk vector, each chunk once, in filing order. A failed
    search is skipped."""
    found: Dict[str, NarrativeChunkResult] = {}
    for query in FALLBACK_QUERIES:
        try:
            chunks = retrieve_10k_narrative(
                ticker, fiscal_year, query, section_item=RISK_SECTION_ITEM, limit=FALLBACK_RESULTS_PER_QUERY
            )
        except Exception as e:
            logger.warning(f"Risk fallback search failed for {ticker} FY{fiscal_year} ({query!r}): {e}")
            continue
        for chunk in chunks:
            found.setdefault(chunk.chunk_id, chunk)
    return sorted(found.values(), key=lambda c: c.chunk_index)


def locate_legal_proceedings(ticker: str, fiscal_year: int) -> LegalProceedings:
    """Pending legal matters from Item 3, or from the legal note of the financial statements (Item 8, or Item 15
    where the statements are filed as an exhibit); a lookup failure reads as none found."""
    try:
        item3 = locate_section_chunks(ticker, fiscal_year, LEGAL_SECTION_ITEM)[0]
        notes = [c for item in STATEMENT_NOTE_ITEMS for c in locate_section_chunks(ticker, fiscal_year, item)[0]]
    except Exception as e:
        logger.warning(f"Legal proceedings lookup failed for {ticker} FY{fiscal_year}: {e}")
        return LegalProceedings()
    return gather_legal_proceedings(item3, notes)


def coverage_notes(
    ticker: str,
    fiscal_year: int,
    coverage_mode: str,
    located_by: str,
    prior_year: Optional[int],
    has_diff: bool,
    legal_source: str,
) -> List[str]:
    """Data-quality notes on how Item 1A was read, whether the prior year could be compared and where the pending
    legal matters were read."""
    notes: List[str] = []
    if coverage_mode == "rag_fallback":
        notes.append(
            f"Item 1A could not be located in the {ticker} FY{fiscal_year} 10-K (no section label or heading); "
            "risks were sourced through hybrid retrieval across the filing and may be incomplete."
        )
    if located_by == "heading_boundary":
        notes.append(
            "Item 1A was located from the filing's own section headings because the stored section labels were wrong; "
            "consider re-ingesting this filing."
        )
    elif coverage_mode == "budgeted_section":
        notes.append("Item 1A exceeded the context budget; non-summary paragraphs were truncated to their lead text.")
    if prior_year and not has_diff:
        notes.append(f"Prior-year (FY{prior_year}) Item 1A unavailable; year-over-year change not assessed.")
    if legal_source == "none":
        notes.append("Neither Item 3 nor a legal-proceedings note was found; litigation risks rest on Item 1A alone.")
    return notes

