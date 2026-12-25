"""Checks one ingested 10-K: every field our extraction reads from it, graded against the filing's reviewed answer key
(the frozen eval and dev key, or the holdout's sealed key).

Shared by `run.py` (one filing in detail) and `scorecard.py` (every ingested filing in one grid).
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

from app.agents.specialized.financial_auditor.context.extract import (
    ExtractionResult,
    build_note_grids,
    build_statement_grids,
    extract_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.tagged import extract_tagged
from app.agents.specialized.financial_auditor.context.fetch import (
    fetch_debt_note_tables,
    fetch_statement_tables,
    fetch_supporting_tables,
)
from app.database import SessionLocal
from app.models import Document, DocumentChunk
from evals.extraction.compare import Band, Comparison, grade
from evals.extraction.diagnose import Location, StoredChunk, diagnose
from evals.extraction.field import SecAnswer, XbrlField
from evals.extraction.free_cash_flow import fields as free_cash_flow
from evals.extraction.key_slice import FilingCells, cell_answer
from evals.extraction.llm_cache import CACHE_DIR, cached
from evals.extraction.valuation_bridge import fields as valuation_bridge
from evals.extraction.working_capital_and_returns import fields as working_capital_and_returns

GROUPS = {
    "valuation_bridge": valuation_bridge.FIELDS,
    "free_cash_flow": free_cash_flow.FIELDS,
    "working_capital_and_returns": working_capital_and_returns.FIELDS,
}


@dataclass(frozen=True)
class IngestedFiling:
    """An ingested 10-K and every chunk stored for it (tables and narrative)."""

    ticker: str
    fiscal_year: int
    period_end: str
    chunks: Tuple[StoredChunk, ...]


@dataclass(frozen=True)
class CheckedField:
    """One field of one filing: our value, the key's answer, the grade and, for a FAIL, where the key's value sits."""

    group: str
    field: XbrlField
    ours: Optional[float]
    answer: Optional[SecAnswer]
    result: Comparison
    locations: Tuple[Location, ...] = ()
    status: Optional[str] = None  # the tagged extractor's status for the field (picked, not reported, gap: ...)

    @property
    def key(self) -> Optional[float]:
        return self.answer.value if self.answer else None


def ingested_10ks() -> List[Tuple[str, int]]:
    """(ticker, fiscal year) of every ingested 10-K with a period end date, by ticker then year."""
    db = SessionLocal()
    try:
        rows = (
            db.query(Document.ticker, Document.fiscal_year)
            .filter(Document.filing_type == "10-K", Document.period_end_date.isnot(None))
            .order_by(Document.ticker, Document.fiscal_year)
            .all()
        )
    finally:
        db.close()
    return [(ticker, fiscal_year) for ticker, fiscal_year in rows]


def load_filing(ticker: str, fiscal_year: int) -> IngestedFiling:
    db = SessionLocal()
    try:
        doc = (
            db.query(Document)
            .filter(Document.ticker == ticker, Document.fiscal_year == fiscal_year, Document.filing_type == "10-K")
            .first()
        )
        if doc is None or not doc.period_end_date:
            raise SystemExit(f"No ingested 10-K with a period end date for {ticker} FY{fiscal_year}.")
        chunks = tuple(
            StoredChunk(c.id, c.chunk_index, c.item, c.chunk_type, c.content)
            for c in db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).order_by(DocumentChunk.chunk_index)
        )
        return IngestedFiling(ticker, fiscal_year, doc.period_end_date, chunks)
    finally:
        db.close()


def names_extraction(ticker: str, fiscal_year: int) -> ExtractionResult:
    """The filing's fields in millions ($ or shares), extracted exactly as the Financial Auditor does it."""
    tables = fetch_statement_tables(ticker, fiscal_year, [fiscal_year])
    debt_notes = build_note_grids(fetch_debt_note_tables(ticker, fiscal_year, [fiscal_year]))
    supporting = build_note_grids(fetch_supporting_tables(ticker, fiscal_year, [fiscal_year]))
    return extract_audit_inputs(build_statement_grids(tables), fiscal_year, debt_notes=debt_notes,
                                supporting_notes=supporting)


@lru_cache(maxsize=None)
def our_extraction(ticker: str, fiscal_year: int, extractor: str = "names", layers: int = 4) -> ExtractionResult:
    """The filing's fields from the chosen extractor: `names` (the Auditor's today) or `tagged` (iXBRL facts, layers
    4 or 6; at 6 every model answer is cached under evals/.cache/decisions/)."""
    if extractor == "tagged":
        if layers == 6:
            return extract_tagged(ticker, fiscal_year, layers=6, llm=cached(), cache_dir=CACHE_DIR)
        return extract_tagged(ticker, fiscal_year)
    return names_extraction(ticker, fiscal_year)


def check_filing(filing: IngestedFiling, cells: FilingCells, key_name: str, extractor: str = "names",
                 layers: int = 4) -> List[CheckedField]:
    """Every field of every group, in order, graded against `cells` (the filing's slice of the key named `key_name`).

    An agreed or decided cell is graded; an unclear cell is UNCLEAR and a field the filing does not report NO KEY,
    both left out of the score. A field the key does not grade at all (a sealed key of a few chosen fields) is skipped.
    """
    extraction = our_extraction(filing.ticker, filing.fiscal_year, extractor, layers)
    # The Auditor keeps some year-long values (weighted diluted shares) with the balance sheet; the keys never overlap.
    ours_by_name = {**extraction.annual.get(filing.fiscal_year, {}), **extraction.balance.get(filing.fiscal_year, {})}
    provenance = getattr(extraction, "field_provenance", None) or {}

    checked = []
    for group, fields in GROUPS.items():
        for field in fields:
            if field.name not in cells:
                continue
            status = field_status(provenance, filing.fiscal_year, field)
            ours = field.our_value(ours_by_name)
            # The tagged extractor says itself when a line is not reported (0); a gap or a field it never resolved is
            # no value, never a zero filled in for it.
            if extractor == "tagged" and status != "not reported" and not any(
                    ours_by_name.get(key) is not None for key in (field.our_keys or (field.name,))):
                ours = None
            # A sum (total debt) with a part withheld is no value: the parts found would understate it.
            if extractor == "tagged" and partial_sum(provenance, filing.fiscal_year, field, ours_by_name):
                ours = ours_by_name.get(field.name)  # unless the sum itself was read without its split
                status = "picked" if ours is not None else status
            answer, unclear = cell_answer(cells[field.name], key_name)
            if unclear:
                checked.append(CheckedField(group, field, ours, None, Comparison(Band.UNCLEAR, None, None)))
                continue
            result = grade(ours, answer.value if answer else None)
            locations: Tuple[Location, ...] = ()
            # A key value of 0 has nothing to search for: every dash in the filing would match it.
            if result.band not in (Band.PASS, Band.NO_KEY) and answer.value:
                locations = diagnose(field.name, answer, list(filing.chunks))
            checked.append(CheckedField(group, field, ours, answer, result, locations, status))
    return checked


def partial_sum(provenance: dict, fiscal_year: int, field: XbrlField, ours_by_name: dict) -> bool:
    """The field adds several extraction keys and one of them is a gap (not one the filing does not report)."""
    keys = field.our_keys or (field.name,)
    if len(keys) < 2:
        return False
    for key in keys:
        status = provenance.get(f"FY{fiscal_year}.{key}", {}).get("status")
        if ours_by_name.get(key) is None and status != "not reported":
            return True
    return False


def field_status(provenance: dict, fiscal_year: int, field: XbrlField) -> Optional[str]:
    """The extractor's status for the field: the first non-picked status of its keys, else picked (None when the
    extractor records no status, as the names extractor)."""
    statuses = [provenance.get(f"FY{fiscal_year}.{key}", {}).get("status") for key in (field.our_keys or (field.name,))]
    statuses = [s for s in statuses if s]
    if not statuses:
        return None
    return next((s for s in statuses if s != "picked"), "picked")
