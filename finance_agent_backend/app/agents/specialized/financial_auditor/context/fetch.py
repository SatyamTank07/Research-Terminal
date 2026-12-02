"""Which filings the audit reads: the audit window, the Item 8 primary statements behind it and the footnote
tables that disclose one-off items."""

import logging
from typing import Any, Collection, Dict, List, Optional

from app.agents.shared.filing.table_search import retrieve_10k_tables

logger = logging.getLogger("finance_agent.agents.financial_auditor")

STATEMENT_TYPES = ("income_statement", "balance_sheet", "cash_flow")
MAX_FILINGS = 3

# One search per kind of one-off item an analyst strips from reported earnings, plus the tax note.
FOOTNOTE_KEYWORDS = (
    "restructuring",
    "impairment",
    "valuation allowance",
    "income tax",
    "other income",
    "gain on",
    "loss on",
    "litigation",
    "regulatory credits",
    "discontinued",
)
FOOTNOTE_RESULTS_PER_KEYWORD = 4
FOOTNOTE_CHAR_BUDGET = 20_000

# The debt note: some filers fold the current portion of long-term debt into another balance-sheet line
# ("Accrued expenses and other") and print the amount only in the note's debt roll-forward ("long-term debt");
# others merge finance leases into their debt lines and split them out in a debt table ("total debt").
DEBT_NOTE_KEYWORDS = ("long-term debt", "total debt")
DEBT_NOTE_RESULTS = 10


def resolve_audit_window(fiscal_year: int, available_fiscal_years: Optional[List[int]]) -> List[int]:
    """3 contiguous years by default; up to 5 when a filing exists for every year in the span."""
    window = [fiscal_year - 2, fiscal_year - 1, fiscal_year]
    if available_fiscal_years:
        avail = {y for y in available_fiscal_years if y <= fiscal_year}
        for candidate_min in range(fiscal_year - 4, fiscal_year - 2):
            span = list(range(candidate_min, fiscal_year + 1))
            if all(y in avail for y in span):
                return span
    return window


def _filing_years(fiscal_year: int, available_fiscal_years: Optional[List[int]]) -> List[int]:
    """The target filing and up to two prior filings, newest first."""
    prior = sorted((y for y in (available_fiscal_years or []) if y < fiscal_year), reverse=True)
    return [fiscal_year] + prior[: MAX_FILINGS - 1]


def fetch_statement_tables(
    ticker: str,
    fiscal_year: int,
    available_fiscal_years: Optional[List[int]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieves the primary statements for the target filing and up to two prior filings (newest first)."""
    from app.database import SessionLocal

    tables: Dict[str, List[Dict[str, Any]]] = {st: [] for st in STATEMENT_TYPES}
    db = None
    try:
        db = SessionLocal()
        for fy in _filing_years(fiscal_year, available_fiscal_years):
            for st in STATEMENT_TYPES:
                for res in retrieve_10k_tables(ticker, fy, statement_type=st, limit=1, db=db):
                    tables[st].append(res.model_dump())
    except Exception as e:
        logger.warning(f"Statement pre-fetch failed for {ticker} FY{fiscal_year}: {e}")
        return {}
    finally:
        if db is not None:
            db.close()
    return tables


def fetch_debt_note_tables(
    ticker: str,
    fiscal_year: int,
    available_fiscal_years: Optional[List[int]],
) -> List[Dict[str, Any]]:
    """The tables matching `DEBT_NOTE_KEYWORDS` in each filing `fetch_statement_tables` reads (newest filing first,
    each table once); extraction keeps only a debt note that ties out to the balance sheet. A failed search returns
    what was found."""
    from app.database import SessionLocal

    tables: List[Dict[str, Any]] = []
    seen = set()
    db = None
    try:
        db = SessionLocal()
        for fy in _filing_years(fiscal_year, available_fiscal_years):
            for keyword in DEBT_NOTE_KEYWORDS:
                for hit in retrieve_10k_tables(ticker, fy, keyword_filter=keyword, limit=DEBT_NOTE_RESULTS, db=db):
                    if hit.chunk_id not in seen:
                        seen.add(hit.chunk_id)
                        tables.append(hit.model_dump())
    except Exception as e:
        logger.warning(f"Debt note fetch failed for {ticker} FY{fiscal_year}: {e}")
    finally:
        if db is not None:
            db.close()
    return tables


def fetch_footnote_tables(
    ticker: str,
    fiscal_year: int,
    exclude_chunk_ids: Collection[str] = (),
) -> List[Dict[str, Any]]:
    """The target filing's footnote tables: one search per `FOOTNOTE_KEYWORDS` entry, in that order, each table once,
    statement tables skipped, whole tables while they fit `FOOTNOTE_CHAR_BUDGET`. A failed search is skipped."""
    from app.database import SessionLocal

    seen = set(exclude_chunk_ids)
    tables: List[Dict[str, Any]] = []
    used = 0
    db = None
    try:
        db = SessionLocal()
        for keyword in FOOTNOTE_KEYWORDS:
            try:
                hits = retrieve_10k_tables(
                    ticker, fiscal_year, keyword_filter=keyword, limit=FOOTNOTE_RESULTS_PER_KEYWORD, db=db
                )
            except Exception as e:
                logger.warning(f"Footnote search '{keyword}' failed for {ticker} FY{fiscal_year}: {e}")
                continue
            for hit in hits:
                if hit.chunk_id in seen:
                    continue
                seen.add(hit.chunk_id)
                if used + len(hit.table_markdown) > FOOTNOTE_CHAR_BUDGET:
                    continue
                used += len(hit.table_markdown)
                tables.append(hit.model_dump())
    except Exception as e:
        logger.warning(f"Footnote fetch failed for {ticker} FY{fiscal_year}: {e}")
    finally:
        if db is not None:
            db.close()
    return tables
