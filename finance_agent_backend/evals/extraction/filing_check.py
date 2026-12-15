"""Checks one ingested 10-K: every field our extraction reads from it, graded against the SEC answer key.

Shared by `run.py` (one filing in detail) and `scorecard.py` (every ingested filing in one grid).
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.agents.specialized.financial_auditor.context.extract import (
    ExtractionResult,
    build_note_grids,
    build_statement_grids,
    extract_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.fetch import (
    fetch_debt_note_tables,
    fetch_statement_tables,
    fetch_supporting_tables,
)
from app.database import SessionLocal
from app.models import Document, DocumentChunk
from evals.extraction.accepted import accepted_difference
from evals.extraction.compare import Band, Comparison, grade
from evals.extraction.diagnose import Location, StoredChunk, diagnose
from evals.extraction.field import SecAnswer, XbrlField
from evals.extraction.free_cash_flow import fields as free_cash_flow
from evals.extraction.key_slice import KeyCell
from evals.extraction.sealed_key import sealed_answer
from evals.extraction.sec_xbrl import original_filing, sec_answer, sec_fact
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
    """One field of one filing: our value, the SEC answer, the grade and, for a FAIL, where the SEC value sits."""

    group: str
    field: XbrlField
    ours: Optional[float]
    answer: Optional[SecAnswer]
    result: Comparison
    locations: Tuple[Location, ...] = ()

    @property
    def sec(self) -> Optional[float]:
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


def our_extraction(ticker: str, fiscal_year: int) -> ExtractionResult:
    """The filing's fields in millions ($ or shares), extracted exactly as the Financial Auditor does it."""
    tables = fetch_statement_tables(ticker, fiscal_year, [fiscal_year])
    debt_notes = build_note_grids(fetch_debt_note_tables(ticker, fiscal_year, [fiscal_year]))
    supporting = build_note_grids(fetch_supporting_tables(ticker, fiscal_year, [fiscal_year]))
    return extract_audit_inputs(build_statement_grids(tables), fiscal_year, debt_notes=debt_notes,
                                supporting_notes=supporting)


def grade_field(
    field: XbrlField, ours: Optional[float], answer: Optional[SecAnswer], ticker: str, fiscal_year: int,
    us_gaap: Dict[str, Any], period_end: str, accession: Optional[str],
) -> Comparison:
    """Our value against the SEC answer; a FAIL on a reviewed difference is ACCEPTED only when our value is on its alternative."""
    result = grade(ours, answer.value if answer else None)
    if result.band in (Band.PASS, Band.NO_KEY):
        return result
    entry = accepted_difference(ticker, fiscal_year, field.name)
    if entry is None:
        return result
    alternative = None
    for tag in entry.tags:
        fact = sec_fact(us_gaap, tag, field.kind, period_end, accession, field.unit)
        if fact is not None:
            alternative = fact.value
            break
    if entry.holds(ours, result.diff_pct, alternative):
        return Comparison(Band.ACCEPTED, result.diff_musd, result.diff_pct, entry.reason)
    return result


def check_filing(
    filing: IngestedFiling, us_gaap: Dict[str, Any], sealed: Optional[Dict[str, KeyCell]] = None,
) -> Tuple[Optional[str], List[CheckedField]]:
    """The SEC accession graded against (the year's original 10-K) and every field of every group, in order.

    `sealed`: a holdout filing's cells from the sealed key, graded against instead of the SEC recipes; an unclear cell
    is UNCLEAR, left out of the score.
    """
    extraction = our_extraction(filing.ticker, filing.fiscal_year)
    # The Auditor keeps some year-long values (weighted diluted shares) with the balance sheet; the keys never overlap.
    ours_by_name = {**extraction.annual.get(filing.fiscal_year, {}), **extraction.balance.get(filing.fiscal_year, {})}
    accession = original_filing(us_gaap, filing.period_end)

    checked = []
    for group, fields in GROUPS.items():
        for field in fields:
            ours = field.our_value(ours_by_name)
            if sealed is not None:
                answer, unclear = sealed_answer(sealed[field.name])
                if unclear:
                    checked.append(CheckedField(group, field, ours, None, Comparison(Band.UNCLEAR, None, None)))
                    continue
            else:
                answer = sec_answer(us_gaap, field, filing.period_end, accession)
            result = grade_field(field, ours, answer, filing.ticker, filing.fiscal_year, us_gaap, filing.period_end, accession)
            locations: Tuple[Location, ...] = ()
            # A SEC value of 0 has nothing to search for: every dash in the filing would match it.
            if result.band not in (Band.PASS, Band.NO_KEY) and answer.value:
                locations = diagnose(field.name, answer, list(filing.chunks))
            checked.append(CheckedField(group, field, ours, answer, result, locations))
    return accession, checked
