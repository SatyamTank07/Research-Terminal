"""The 10-Ks ingestion stored, read from the document catalog."""

from dataclasses import dataclass
from typing import List, Optional

from app.database import SessionLocal
from app.models import Document


@dataclass(frozen=True)
class StoredFiling:
    ticker: str
    fiscal_year: int
    period_end: Optional[str]
    source_filename: str

    @property
    def label(self) -> str:
        return f"{self.ticker} {self.fiscal_year}"


def stored_10ks(ticker: Optional[str] = None) -> List[StoredFiling]:
    """Every stored 10-K (one company's when `ticker` is given), by ticker then fiscal year."""
    db = SessionLocal()
    try:
        query = db.query(Document).filter(Document.filing_type == "10-K")
        if ticker:
            query = query.filter(Document.ticker == ticker.upper())
        return [
            StoredFiling(d.ticker, d.fiscal_year, d.period_end_date, d.source_filename)
            for d in query.order_by(Document.ticker, Document.fiscal_year)
        ]
    finally:
        db.close()
