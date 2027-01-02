"""The 10-Ks ingestion stored, read from the document catalog."""

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.database import SessionLocal
from app.models import Document, DocumentChunk


@dataclass(frozen=True)
class StoredFiling:
    ticker: str
    fiscal_year: int
    period_end: Optional[str]
    source_filename: str

    @property
    def label(self) -> str:
        return f"{self.ticker} {self.fiscal_year}"


def stored_text_by_label(filing: StoredFiling) -> Dict[str, str]:
    """Every stored chunk's text (narrative and tables), joined per item label ("Item 1A", "Cover Page"...)."""
    db = SessionLocal()
    try:
        rows = (
            db.query(DocumentChunk.item, DocumentChunk.content)
            .join(Document, Document.id == DocumentChunk.document_id)
            .filter(Document.ticker == filing.ticker, Document.fiscal_year == filing.fiscal_year, Document.filing_type == "10-K")
            .order_by(DocumentChunk.chunk_index)
        )
        text: Dict[str, List[str]] = {}
        for label, content in rows:
            text.setdefault(label or "", []).append(content)
        return {label: "\n".join(parts) for label, parts in text.items()}
    finally:
        db.close()


@dataclass(frozen=True)
class StoredTable:
    chunk_id: str
    item: str  # the label it is stored under ("Item 8", "Cover Page"...)
    content: str
    grid: bool = False  # stored as ingestion's compact HTML grid (chunk metadata table_format "grid")


def stored_tables(filing: StoredFiling) -> List[StoredTable]:
    """Every stored table chunk of the filing, in filing order."""
    db = SessionLocal()
    try:
        rows = (
            db.query(DocumentChunk.id, DocumentChunk.item, DocumentChunk.content, DocumentChunk.metadata_)
            .join(Document, Document.id == DocumentChunk.document_id)
            .filter(
                Document.ticker == filing.ticker,
                Document.fiscal_year == filing.fiscal_year,
                Document.filing_type == "10-K",
                DocumentChunk.chunk_type == "table",
            )
            .order_by(DocumentChunk.chunk_index)
        )
        return [
            StoredTable(str(chunk_id), label or "", content, (meta or {}).get("table_format") == "grid")
            for chunk_id, label, content, meta in rows
        ]
    finally:
        db.close()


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
