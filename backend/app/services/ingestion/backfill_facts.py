"""Gives already-ingested filings their tagged facts, from the stored .htm, without re-chunking or re-embedding.

For each stored 10-K the filing is parsed and chunked again (no LLM, no embedding), and each table chunk this produces is
matched, in reading order, to the stored table chunk with the same content. A match gives the stored chunk its table
positions (`table_indices` in its metadata, as a new ingestion writes them) and links the facts of those tables to it.
The document's earlier facts are replaced, so the command can be re-run. A table that matches no stored chunk keeps its
facts unlinked and is counted.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m app.services.ingestion.backfill_facts [--ticker AAPL ...] [--totals-only]
"""

import argparse
import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from app.models import Document, DocumentChunk, FilingFact
from app.services.ingestion.chunker import ChunkItem, SECChunker
from app.services.ingestion.fact_store import fact_rows
from app.services.ingestion.sec_parser import SECParser

FILINGS_DIR = Path(__file__).resolve().parents[3] / "data" / "sec_filings"

logger = logging.getLogger("finance_agent.ingestion.backfill_facts")


@dataclass
class Backfilled:
    facts: int = 0
    in_tables: int = 0
    linked: int = 0
    tables: int = 0
    tables_matched: int = 0

    def add(self, other: "Backfilled") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def line(self) -> str:
        return (f"facts {self.facts} (in tables {self.in_tables}, linked to a chunk {self.linked}); "
                f"table chunks matched {self.tables_matched}/{self.tables}")


def match_tables(fresh: Iterable[ChunkItem], stored: Iterable[DocumentChunk]) -> Tuple[Dict[int, DocumentChunk], int, int]:
    """Table position -> stored chunk, by equal content in reading order; and (fresh tables, matched tables)."""
    by_content: Dict[str, Deque[DocumentChunk]] = defaultdict(deque)
    for chunk in stored:
        by_content[chunk.content].append(chunk)
    by_table: Dict[int, DocumentChunk] = {}
    tables = matched = 0
    for item in fresh:
        tables += 1
        queue = by_content.get(item.content)
        if not queue:
            continue
        chunk = queue.popleft()
        matched += 1
        for position in item.metadata.get("table_indices") or []:
            by_table[position] = chunk
    return by_table, tables, matched


def backfill_document(db: Session, doc: Document, path: Path) -> Backfilled:
    metadata, sections = SECParser().parse(str(path))
    fresh = [c for c in SECChunker().chunk_document(metadata, sections) if c.chunk_type == "table"]
    stored = (db.query(DocumentChunk)
              .filter(DocumentChunk.document_id == doc.id, DocumentChunk.chunk_type == "table")
              .order_by(DocumentChunk.chunk_index).all())
    by_table, tables, matched = match_tables(fresh, stored)

    for position, chunk in by_table.items():
        meta = dict(chunk.metadata_ or {})
        positions = sorted(set(meta.get("table_indices") or []) | {position})
        if meta.get("table_indices") != positions:
            meta["table_indices"] = positions
            chunk.metadata_ = meta
            flag_modified(chunk, "metadata_")

    db.query(FilingFact).filter(FilingFact.document_id == doc.id).delete(synchronize_session=False)
    rows = fact_rows(doc.id, metadata.facts, {position: chunk.id for position, chunk in by_table.items()})
    db.add_all(rows)
    db.commit()
    return Backfilled(facts=len(rows), in_tables=sum(r.table_index is not None for r in rows),
                      linked=sum(r.chunk_id is not None for r in rows), tables=tables, tables_matched=matched)


def backfill(db: Session, tickers: Optional[List[str]] = None, totals_only: bool = False) -> Backfilled:
    query = db.query(Document).filter(Document.filing_type == "10-K")
    if tickers:
        query = query.filter(Document.ticker.in_([t.upper() for t in tickers]))
    total, missing = Backfilled(), []
    for doc in query.order_by(Document.ticker, Document.fiscal_year).all():
        path = FILINGS_DIR / doc.ticker / doc.source_filename
        if not path.exists():
            missing.append(f"{doc.ticker} {doc.fiscal_year}")
            continue
        done = backfill_document(db, doc, path)
        total.add(done)
        if not totals_only:
            print(f"{doc.ticker} {doc.fiscal_year}: {done.line()}", flush=True)
    print(f"All: {total.line()}")
    if missing:
        print(f"File not stored, not backfilled: {', '.join(missing)}" if not totals_only
              else f"File not stored, not backfilled: {len(missing)} filings")
    return total


def main() -> int:
    from app.database import SessionLocal

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", action="append", help="limit to a ticker (repeatable)")
    parser.add_argument("--totals-only", action="store_true", help="print only the totals (for holdout filings)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    db = SessionLocal()
    try:
        backfill(db, args.ticker, args.totals_only)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
