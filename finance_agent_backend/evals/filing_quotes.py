"""The quotes behind hand-made labels: read the stored filing and check that each quote still stands where its label says."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from sqlalchemy.exc import SQLAlchemyError

from app.agents.specialized.business_strategist import FilingChunk
from app.agents.specialized.business_strategist.context import load_filing_chunks


@dataclass(frozen=True)
class LabelQuote:
    chunk_id: str
    item: str
    quote: str
    decisive: bool = True  # False: it backs the label up, but would not be enough without the other quote


def stored_chunks(ticker: str, fiscal_year: int) -> List[FilingChunk]:
    """The stored filing; empty, and said so, when the database does not give it."""
    name = f"{ticker} FY{fiscal_year}"
    try:
        chunks = load_filing_chunks(ticker, fiscal_year)
    except SQLAlchemyError as e:
        print(f"\n{name}: the stored filing cannot be read ({type(e).__name__})")
        return []
    if not chunks:
        print(f"\n{name}: the filing is not stored")
    return chunks


def misplaced_quotes(named: Sequence[Tuple[str, Sequence[LabelQuote]]], chunks: Sequence[FilingChunk]) -> List[str]:
    """Labels, given by name with their quotes, whose quote is not word for word in its chunk and Item, which a re-ingested
    filing can cause."""
    held: Dict[str, Tuple[Optional[str], str]] = {c.chunk_id: (c.item, " ".join(c.content.split())) for c in chunks}
    found = []
    for name, quotes in named:
        for quote in quotes:
            item, text = held.get(quote.chunk_id, (None, ""))
            if item != quote.item or " ".join(quote.quote.split()) not in text:
                found.append(f"{name}: a quote is not in chunk {quote.chunk_id} of {quote.item}")
    return found
