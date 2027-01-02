"""How complete and correct the tagged-fact store is, per filing, read from the database.

Per filing:
  SEC match        the stored non-dimensional us-gaap facts against SEC companyfacts for that accession, both ways
                   (eval and dev filings whose SEC file is cached; see reader_check.py)
  linked           facts printed in a table that are linked to the table chunk printing them
  statements       statement table chunks (balance sheet, income, cash flow) that hold facts
  linkbases        calculation and presentation arcs stored
  unreadable       facts in a display format the reader does not know

Holdout filings are shown as one aggregate line (no filing named), never checked against SEC.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.facts.scorecard [--ticker AAPL ...] [--holdout] [--save-baseline]
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from evals.facts.reader_check import Key, compare, sec_keys, sec_unit

BASELINE_PATH = Path(__file__).resolve().parents[1] / "baselines" / "facts.json"


@dataclass
class FactStoreCard:
    ticker: str
    fiscal_year: int
    facts: int = 0
    unreadable: int = 0
    in_tables: int = 0
    linked: int = 0
    statement_chunks: int = 0
    statement_chunks_with_facts: int = 0
    calculation_arcs: int = 0
    presentation_arcs: int = 0
    sec_facts: Optional[int] = None  # None: not checked (holdout, or SEC file not cached)
    sec_found: Optional[int] = None
    ours: Optional[int] = None
    ours_listed: Optional[int] = None

    def line(self) -> str:
        sec = ("SEC not checked" if self.sec_facts is None else
               f"SEC found {self.sec_found}/{self.sec_facts}, ours listed {self.ours_listed}/{self.ours}")
        return (f"facts {self.facts}, linked {self.linked}/{self.in_tables}, statements with facts "
                f"{self.statement_chunks_with_facts}/{self.statement_chunks}, arcs calc {self.calculation_arcs} / "
                f"pres {self.presentation_arcs}, unreadable {self.unreadable}; {sec}")


def stored_keys(rows) -> Dict[Key, Set[Tuple[float, Optional[int]]]]:
    """The stored non-dimensional us-gaap facts with a value, keyed as reader_check keys the reader's."""
    keys: Dict[Key, Set[Tuple[float, Optional[int]]]] = {}
    for row in rows:
        if row.value is None or row.dimensions or not row.concept.startswith("us-gaap:"):
            continue
        start = None if row.period_start == row.period_end else row.period_start
        keys.setdefault((row.concept.split(":", 1)[1], start, row.period_end, sec_unit(row.unit)), set()).add(
            (row.value, row.decimals))
    return keys


def card_for(db, doc, check_sec: bool) -> FactStoreCard:
    from app.models import DocumentChunk, FilingFact, FilingLinkbaseArc

    rows = db.query(FilingFact).filter(FilingFact.document_id == doc.id).all()
    chunks = (db.query(DocumentChunk.id, DocumentChunk.metadata_)
              .filter(DocumentChunk.document_id == doc.id, DocumentChunk.chunk_type == "table").all())
    statements = {cid for cid, meta in chunks if (meta or {}).get("statement", "none") != "none"}
    with_facts = {row.chunk_id for row in rows if row.chunk_id}
    arcs = db.query(FilingLinkbaseArc.kind).filter(FilingLinkbaseArc.document_id == doc.id).all()
    card = FactStoreCard(
        doc.ticker, doc.fiscal_year, facts=len(rows), unreadable=sum(r.unreadable for r in rows),
        in_tables=sum(r.table_index is not None for r in rows), linked=sum(r.chunk_id is not None for r in rows),
        statement_chunks=len(statements), statement_chunks_with_facts=len(statements & with_facts),
        calculation_arcs=sum(kind == "calculation" for (kind,) in arcs),
        presentation_arcs=sum(kind == "presentation" for (kind,) in arcs),
    )
    if check_sec:
        _check_against_sec(card, doc, rows)
    return card


def _check_against_sec(card: FactStoreCard, doc, rows) -> None:
    from evals.extraction.sec_xbrl import CACHE_DIR, original_filing, us_gaap_facts
    from evals.filing_cik import company_cik

    filer = company_cik(doc.ticker, None, False)
    if not (CACHE_DIR / f"CIK{filer:010d}.json").exists():
        return
    us_gaap, _ = us_gaap_facts(doc.ticker, None, company_cik=filer)
    accession = original_filing(us_gaap, doc.period_end_date)
    if accession is None:
        return
    check = compare(stored_keys(rows), sec_keys(us_gaap, accession))
    card.sec_facts, card.sec_found, card.ours, card.ours_listed = (check.sec_facts, check.sec_found, check.ours,
                                                                   check.ours_listed)


def total(cards: List[FactStoreCard]) -> FactStoreCard:
    out = FactStoreCard("ALL", 0)
    for name in ("facts", "unreadable", "in_tables", "linked", "statement_chunks", "statement_chunks_with_facts",
                 "calculation_arcs", "presentation_arcs"):
        setattr(out, name, sum(getattr(c, name) for c in cards))
    checked = [c for c in cards if c.sec_facts is not None]
    if checked:
        for name in ("sec_facts", "sec_found", "ours", "ours_listed"):
            setattr(out, name, sum(getattr(c, name) for c in checked))
    return out


def main() -> int:
    from app.database import SessionLocal
    from app.models import Document
    from evals.ingest_eval_set import HOLDOUT

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", action="append", help="limit to a ticker (repeatable)")
    parser.add_argument("--holdout", action="store_true", help="the holdout filings, as one aggregate line")
    parser.add_argument("--save-baseline", action="store_true", help="save the eval and dev cards as the baseline")
    args = parser.parse_args()
    if args.save_baseline and (args.ticker or args.holdout):
        raise SystemExit("--save-baseline needs the full eval and dev run.")
    db = SessionLocal()
    try:
        docs = (db.query(Document).filter(Document.filing_type == "10-K", Document.period_end_date.isnot(None))
                .order_by(Document.ticker, Document.fiscal_year).all())
        wanted = {t.upper() for t in args.ticker} if args.ticker else None
        docs = [d for d in docs if (d.ticker in HOLDOUT) == args.holdout and (wanted is None or d.ticker in wanted)]
        cards = [card_for(db, doc, check_sec=not args.holdout) for doc in docs]
    finally:
        db.close()
    if not args.holdout:
        for card in cards:
            print(f"{card.ticker} {card.fiscal_year}: {card.line()}")
    print(f"{'Holdout' if args.holdout else 'All'} ({len(cards)} filings): {total(cards).line()}")
    if args.save_baseline:
        BASELINE_PATH.write_text(json.dumps({"run_on": date.today().isoformat(), "total": asdict(total(cards)),
                                             "filings": [asdict(c) for c in cards]}, indent=1) + "\n",
                                 encoding="utf-8")
        print(f"Saved the baseline: {BASELINE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
