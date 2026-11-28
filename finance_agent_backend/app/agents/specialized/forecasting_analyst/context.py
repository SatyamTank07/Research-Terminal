"""Outside data the forecast needs: the Item 7 (MD&A) section that may carry management's outlook.

The section is located like every other 10-K item (stored label, else the filing's own headings); the
outlook search is only the fallback for a filing where Item 7 cannot be found.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from app.agents.shared.filing.narrative_search import NarrativeChunkResult, retrieve_10k_narrative
from app.agents.shared.filing.sections import locate_section_chunks

logger = logging.getLogger("finance_agent.agents.forecasting_analyst")

MDNA_SECTION_ITEM = "Item 7"
MDNA_QUERY = "outlook expect demand growth pricing margins costs capital expenditures guidance"
MDNA_CHUNK_LIMIT = 6
MDNA_SEARCH_CANDIDATES = 20
MDNA_SEARCH_EXCLUDED_ITEMS = frozenset({"Item 1A", "Item 7A"})
MDNA_CHAR_BUDGET = 60_000
MDNA_LEAD_CHARS = 700

HEADING_BOUNDARY_WARNING = (
    "Item 7 was located from the filing's own section headings because the stored section labels were wrong; "
    "consider re-ingesting this filing."
)
SEARCH_FALLBACK_WARNING = (
    "Item 7 could not be located in the {ticker} FY{fiscal_year} 10-K; outlook excerpts were retrieved by search "
    "across the filing (excluding Items 1A and 7A) and may miss management's outlook."
)
NO_CONTEXT_WARNING = "No Item 7 text could be retrieved for {ticker} FY{fiscal_year}; the forecast relies on history."
BUDGETED_SECTION_WARNING = (
    "Item 7 exceeded the context budget; paragraphs without outlook language were cut to their lead text."
)

MdnaLocatedBy = Literal["item_label", "heading_boundary", "search_fallback", "no_context"]
MdnaCoverage = Literal["full_section", "budgeted_section"]


@dataclass(frozen=True)
class MdnaSection:
    """The Item 7 chunks the forecast reads, in filing order, and how they were found."""

    chunks: Tuple[NarrativeChunkResult, ...]
    located_by: MdnaLocatedBy


def search_mdna_chunks(ticker: str, fiscal_year: int) -> List[NarrativeChunkResult]:
    """Top outlook excerpts from across the filing, without risk-factor and market-risk text (their hypothetical
    "could" / "a 10% change would" sentences are not management's outlook); an empty list when retrieval fails.

    Searched filing-wide because this only runs when no chunk carries the Item 7 label: an item filter there
    would match only Item 7A.
    """
    try:
        hits = retrieve_10k_narrative(
            ticker=ticker, fiscal_year=fiscal_year, query=MDNA_QUERY,
            section_item=None, limit=MDNA_SEARCH_CANDIDATES,
        )
    except Exception as e:
        logger.warning(f"MD&A retrieval failed for {ticker} FY{fiscal_year}: {e}")
        return []
    return [hit for hit in hits if hit.item not in MDNA_SEARCH_EXCLUDED_ITEMS][:MDNA_CHUNK_LIMIT]


def read_mdna_section(ticker: str, fiscal_year: int) -> MdnaSection:
    """The whole located Item 7; the outlook search only when the section cannot be located."""
    try:
        chunks, located_by = locate_section_chunks(ticker, fiscal_year, MDNA_SECTION_ITEM)
    except Exception as e:
        logger.warning(f"Item 7 lookup failed for {ticker} FY{fiscal_year}: {e}")
        chunks, located_by = [], "not_found"
    if chunks:
        return MdnaSection(chunks=tuple(chunks), located_by=located_by)
    found = search_mdna_chunks(ticker, fiscal_year)
    return MdnaSection(chunks=tuple(found), located_by="search_fallback" if found else "no_context")


def render_mdna_excerpts(
    chunks: Sequence[NarrativeChunkResult],
    keep_whole: Set[str],
    char_budget: int = MDNA_CHAR_BUDGET,
) -> Tuple[List[Dict[str, str]], MdnaCoverage]:
    """Prompt excerpts in filing order. Within budget every chunk is whole ("full_section"); over budget the
    `keep_whole` chunks stay whole and the rest are cut to their lead text ("budgeted_section")."""
    texts = [(chunk, " ".join((chunk.content or "").split())) for chunk in chunks]
    if sum(len(text) for _, text in texts) <= char_budget:
        return [_excerpt(chunk, text) for chunk, text in texts], "full_section"
    excerpts = []
    for chunk, text in texts:
        if chunk.chunk_id not in keep_whole and len(text) > MDNA_LEAD_CHARS:
            text = text[:MDNA_LEAD_CHARS] + " [...]"
        excerpts.append(_excerpt(chunk, text))
    return excerpts, "budgeted_section"


def _excerpt(chunk: NarrativeChunkResult, text: str) -> Dict[str, str]:
    return {"chunk_id": chunk.chunk_id, "breadcrumb": chunk.breadcrumb, "text": text}


def mdna_coverage_warnings(
    located_by: MdnaLocatedBy, coverage: Optional[MdnaCoverage], ticker: str, fiscal_year: int
) -> List[str]:
    """Forecast warnings on how Item 7 was read; `coverage` is None when no prompt was rendered."""
    warnings: List[str] = []
    if located_by == "heading_boundary":
        warnings.append(HEADING_BOUNDARY_WARNING)
    elif located_by == "search_fallback":
        warnings.append(SEARCH_FALLBACK_WARNING.format(ticker=ticker, fiscal_year=fiscal_year))
    elif located_by == "no_context":
        warnings.append(NO_CONTEXT_WARNING.format(ticker=ticker, fiscal_year=fiscal_year))
    if coverage == "budgeted_section":
        warnings.append(BUDGETED_SECTION_WARNING)
    return warnings
