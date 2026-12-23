"""What the Supervisor reads before it decides: the active session, the ingested 10-K catalog and the saved runs."""

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.agents.specialized.report_answerer import ReportRecord
from app.agents.specialized.supervisor.modules.saved_report import RunInfo
from app.database import SessionLocal
from app.models import ANNUAL_REPORT_FILING_TYPE, Document
from app.services import research_run_store  # as a module: the store imports the agents, which import this file

logger = logging.getLogger("finance_agent.agents.supervisor")

CATALOG_HINT_LIMIT = 25


class FilingCatalogError(ValueError):
    """No usable 10-K for the request; the message tells the user which tickers are ingested."""


@dataclass(frozen=True)
class FilingRecord:
    """One ingested 10-K."""

    ticker: str
    company_name: str
    fiscal_year: int
    document_id: str


def active_session(session_state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The conversation's research context, without the transient `pending_action` key."""
    return {k: v for k, v in (session_state or {}).items() if k != "pending_action"}


def describe_catalog() -> str:
    """One sentence on which tickers have an ingested 10-K."""
    db = SessionLocal()
    try:
        return _catalog_hint(db)
    finally:
        db.close()


def _catalog_hint(db, limit: int = CATALOG_HINT_LIMIT) -> str:
    """Short list of ingested tickers (capped so a large catalog never floods the reply)."""
    tickers = [
        row[0]
        for row in db.query(Document.ticker)
        .filter(Document.filing_type == ANNUAL_REPORT_FILING_TYPE)
        .distinct()
        .order_by(Document.ticker)
        .limit(limit + 1)
        .all()
    ]
    if not tickers:
        return "No 10-K filings have been ingested yet; upload one to begin."
    shown = ", ".join(tickers[:limit])
    more = " and others" if len(tickers) > limit else ""
    return f"Ingested 10-K tickers include: {shown}{more}."


def load_filing_catalog(ticker: Optional[str]) -> List[int]:
    """Fiscal years with an ingested 10-K for the ticker, newest first; raises when there are none."""
    resolved_ticker = (ticker or "").strip().upper()
    db = SessionLocal()
    try:
        if not resolved_ticker:
            raise FilingCatalogError(
                f"Could not identify a target stock ticker from the request. {_catalog_hint(db)}"
            )
        year_records = (
            db.query(Document.fiscal_year)
            .filter(Document.ticker == resolved_ticker, Document.filing_type == ANNUAL_REPORT_FILING_TYPE)
            .distinct()
            .order_by(Document.fiscal_year.desc())
            .all()
        )
        available_years = [r[0] for r in year_records]
        if not available_years:
            raise FilingCatalogError(
                f"No ingested 10-K filings found for ticker '{resolved_ticker}'. {_catalog_hint(db)}"
            )
        return available_years
    finally:
        db.close()


def load_filing(ticker: str, fiscal_year: int) -> FilingRecord:
    """The ticker's 10-K for the fiscal year, else its latest one."""
    resolved_ticker = (ticker or "").strip().upper()
    db = SessionLocal()
    try:
        query = db.query(Document).filter(
            Document.ticker == resolved_ticker, Document.filing_type == ANNUAL_REPORT_FILING_TYPE
        )
        doc = query.filter(Document.fiscal_year == fiscal_year).first()
        if not doc:
            doc = query.order_by(Document.fiscal_year.desc()).first()
        return FilingRecord(
            ticker=doc.ticker, company_name=doc.company_name, fiscal_year=doc.fiscal_year, document_id=doc.id
        )
    finally:
        db.close()


def find_saved_runs(user_id: Optional[int], ticker: str) -> Sequence[RunInfo]:
    """The user's own saved runs on the company, newest first; none without a user, or when they cannot be read."""
    if user_id is None:
        return []
    try:
        return research_run_store.find_runs(user_id, ticker)
    except Exception as e:
        logger.exception(f"Saved runs for {ticker} could not be read ({e!r}); the question gets a new report.")
        return []


def load_report_record(runs: Sequence[RunInfo], accepts: Callable[[RunInfo, Dict[str, Any]], bool]) -> Optional[ReportRecord]:
    """The first of the ranked runs that still loads and that `accepts(run, outputs)`, ready to be answered from."""
    for run in runs:
        try:
            saved = research_run_store.load_run(run.id)
        except Exception as e:
            logger.exception(f"Saved run {run.id} could not be read ({e!r}).")
            continue
        if saved is not None and accepts(run, saved.outputs):
            info = saved.info
            return ReportRecord(
                ticker=info.ticker, company_name=info.company_name, fiscal_year=info.fiscal_year,
                report_date=info.created_at.date(), outputs=dict(saved.outputs), prose_slots=saved.prose_slots,
                notes=saved.notes, year_end=_fiscal_year_end(info.ticker, info.fiscal_year),
            )
    return None


def _fiscal_year_end(ticker: str, fiscal_year: int) -> Optional[date]:
    """The last day of the filing's fiscal year; None when it cannot be read, so an answer is never lost to it."""
    db = SessionLocal()
    try:
        row = db.query(Document.period_end_date).filter(
            Document.ticker == ticker, Document.fiscal_year == fiscal_year,
            Document.filing_type == ANNUAL_REPORT_FILING_TYPE).first()
        return date.fromisoformat(row[0][:10]) if row and row[0] else None
    except Exception as e:
        logger.warning(f"Year end of {ticker} FY{fiscal_year} could not be read ({e!r}).")
        return None
    finally:
        db.close()
