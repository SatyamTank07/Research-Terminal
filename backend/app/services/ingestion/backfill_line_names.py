"""Gives already-ingested filings the balance-sheet lines they name for their amounts, from the stored .htm.

Only `filing_line_names` is written: a document's earlier rows are replaced, so the command can be re-run. No download,
no model call; the filing's facts and chunks are not touched. New ingestions save these rows themselves.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m app.services.ingestion.backfill_line_names [--ticker CVX ...] [--totals-only]
"""

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

from sqlalchemy.orm import Session

from app.models import Document, FilingLineName
from app.services.ingestion.fact_store import line_name_rows
from app.services.ingestion.ixbrl_facts import header_facts, line_names

FILINGS_DIR = Path(__file__).resolve().parents[3] / "data" / "sec_filings"


def backfill_document(db: Session, doc: Document, path: Path) -> int:
    """Replaces the document's named lines; how many it has now."""
    html = path.read_text(encoding="utf-8", errors="ignore")
    names = line_names(html)
    rows = line_name_rows(doc.id, names, header_facts(html)[0]) if names else []
    db.query(FilingLineName).filter(FilingLineName.document_id == doc.id).delete(synchronize_session=False)
    db.add_all(rows)
    db.commit()
    return len(rows)


def backfill(db: Session, tickers: Optional[List[str]] = None, totals_only: bool = False) -> Tuple[int, int, int]:
    """(filings read, filings that name a line, filings whose file is not stored)."""
    query = db.query(Document).filter(Document.filing_type == "10-K")
    if tickers:
        query = query.filter(Document.ticker.in_([t.upper() for t in tickers]))
    read = naming = missing = 0
    for doc in query.order_by(Document.ticker, Document.fiscal_year).all():
        path = FILINGS_DIR / doc.ticker / doc.source_filename
        if not path.exists():
            missing += 1
            continue
        count = backfill_document(db, doc, path)
        read, naming = read + 1, naming + bool(count)
        if not totals_only:
            print(f"{doc.ticker} {doc.fiscal_year}: {count} named lines", flush=True)
    print(f"All: {read} filings read, {naming} name a line, {missing} without a stored file")
    return read, naming, missing


def main() -> int:
    from app.database import SessionLocal

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", action="append", help="limit to a ticker (repeatable)")
    parser.add_argument("--totals-only", action="store_true", help="print only the totals (for holdout filings)")
    args = parser.parse_args()
    db = SessionLocal()
    try:
        backfill(db, args.ticker, args.totals_only)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
