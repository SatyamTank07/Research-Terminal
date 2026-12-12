"""Financial-table search over a stored 10-K (lexical scoring of Item 8 statement tables).

Enables quantitative agents (Financial Auditor, Forecaster, Valuation Specialist)
to deterministically retrieve exact, multi-year Markdown financial tables from
ingested SEC 10-K filings without vector embedding distortion or arithmetic hallucination.

Uses Universal US-GAAP / IFRS accounting taxonomy to ensure robust retrieval across
any public company filing without hardcoding company-specific products or divisions.
"""

import logging
import re
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, defer
from sqlalchemy import case, or_, and_, not_

from app.database import SessionLocal
from app.models import ANNUAL_REPORT_FILING_TYPE, Document, DocumentChunk

logger = logging.getLogger("finance_agent.tools.rag_tables")

# ==============================================================================
# 1. Universal US-GAAP / IFRS Accounting Signatures
# ==============================================================================
# Standard financial line items used across all public 10-K filings.
UNIVERSAL_STATEMENT_SIGNATURES: Dict[str, List[str]] = {
    "income_statement": [
        "total net sales",
        "total revenues",
        "operating revenues",
        "net sales",
        "total revenue",
        "operating income",
        "income from operations",
        "costs of sales",
    ],
    "balance_sheet": [
        "current assets",
        "total assets",
        "cash and cash equivalents",
        "total liabilities",
        "shareholders’ equity",
        "stockholders’ equity",
        "total liabilities and stockholders' equity",
        "total liabilities and shareholders' equity",
    ],
    "cash_flow": [
        "cash flows from operating activities",
        "operating activities",
        "cash provided by operating activities",
        "net cash provided by operating activities",
        "investing activities",
        "financing activities",
    ],
    "segments": [
        "segment",
        "reportable segment",
        "disaggregated revenue",
        "geographic information",
        "revenue by reportable segment",
    ],
}

# Normalize common caller aliases
STATEMENT_TYPE_ALIASES: Dict[str, str] = {
    "income": "income_statement",
    "income_statement": "income_statement",
    "operations": "income_statement",
    "statement_of_operations": "income_statement",
    "statements_of_operations": "income_statement",
    "balance": "balance_sheet",
    "balance_sheet": "balance_sheet",
    "balance_sheets": "balance_sheet",
    "consolidated_balance_sheets": "balance_sheet",
    "cash_flow": "cash_flow",
    "cash_flows": "cash_flow",
    "statement_of_cash_flows": "cash_flow",
    "statements_of_cash_flows": "cash_flow",
    "segment": "segments",
    "segments": "segments",
    "segment_reporting": "segments",
}

# Statements ingestion names by their iXBRL concepts (chunk metadata "statement", app/services/ingestion/statement_tags.py)
TAGGED_STATEMENTS = ("income_statement", "balance_sheet", "cash_flow")

# The stored label of the item holding the financial statements and their notes; a keyword search lists its tables first.
FINANCIAL_STATEMENTS_ITEM = "Item 8"

# Columns no table search reads (the 1536-dim vector and the text-search vector): never loaded with the chunk.
UNUSED_CHUNK_COLUMNS = (DocumentChunk.embedding, DocumentChunk.content_tsv)

# Non-financial index/TOC table markers to filter out
INDEX_TABLE_PATTERNS = [
    "%index to consolidated financial statements%",
    "%index to financial statements%",
]


# ==============================================================================
# 2. Structured Output Data Schema
# ==============================================================================
class TableChunkResult(BaseModel):
    """Structured container for a retrieved 10-K financial table with source citations."""
    chunk_id: str = Field(..., description="Unique database UUID of the chunk for citations")
    document_id: str = Field(..., description="Parent 10-K document ID")
    ticker: str = Field(..., description="Stock symbol (e.g. AAPL, TSLA)")
    fiscal_year: int = Field(..., description="Fiscal year of the filing")
    item: str = Field(..., description="SEC 10-K Item (e.g. Item 8, Item 7)")
    breadcrumb: str = Field(..., description="Filing location trail")
    sub_section: Optional[str] = Field(None, description="Section or table title")
    table_markdown: str = Field(..., description="Pristine Markdown representation of the table")
    statement_type: Optional[str] = Field(None, description="Classified standard statement type")
    row_count: int = Field(0, description="Number of table rows")
    column_count: int = Field(0, description="Number of table columns")


# ==============================================================================
# 3. Core Deterministic Retrieval Functions
# ==============================================================================
def _score_statement_table(chunk_content: str, statement_type: Optional[str]) -> int:
    """Scores candidate table chunk to prioritize primary Consolidated Statements over footnotes and segment stubs."""
    if not statement_type:
        return len(chunk_content) // 100

    c = chunk_content.lower()

    # Disqualify non-financial tables, certifications, clawback, and exhibits
    if any(pat in c for pat in [
        "certification of",
        "pursuant to 18 u.s.c",
        "clawback policy",
        "exhibit",
        "index to consolidated financial statements",
    ]):
        return -500

    score = 0
    # Core consolidated statement header boost
    if "consolidated statement" in c or "consolidated statements" in c or "consolidated balance sheet" in c:
        score += 80
    elif "statement of" in c or "statements of" in c or "balance sheet" in c:
        score += 40

    if statement_type == "income_statement":
        if "net income" in c or "net earnings" in c or "net loss" in c:
            score += 60
        if "earnings per share" in c or "per share" in c or "diluted" in c or "basic" in c:
            score += 40
        if "total operating expenses" in c or "costs and expenses" in c or "operating expenses" in c:
            score += 30
        if "operating income" in c or "income from operations" in c:
            score += 30
        # Standard GAAP/IFRS segment or geographic footnote disclosures that lack consolidated net income
        if any(seg in c for seg in ["segment", "reportable segment", "disaggregated", "geographic information", "geographic area"]) and not any(ni in c for ni in ["net income", "net earnings", "net loss"]):
            score -= 60

    elif statement_type == "balance_sheet":
        if "total assets" in c:
            score += 80
        if "total liabilities" in c or "liabilities and stockholders" in c or "liabilities and shareholders" in c:
            score += 60
        if "stockholders' equity" in c or "stockholders’ equity" in c or "shareholders’ equity" in c:
            score += 50
        if "current assets" in c:
            score += 30
        if len(chunk_content) < 600:
            score -= 50

    elif statement_type == "cash_flow":
        if "operating activities" in c or "cash provided by operating activities" in c:
            score += 60
        if "investing activities" in c or "capital expenditures" in c:
            score += 40
        if "financing activities" in c:
            score += 30
        if "net income" in c or "net earnings" in c:
            score += 30
        if len(chunk_content) < 800:
            score -= 50

    # Multi-year coverage boost (tables containing multiple fiscal years)
    years_found = set(re.findall(r"\b(20[12]\d)\b", chunk_content))
    score += min(len(years_found) * 15, 45)

    # Favor substantial, complete statements over tiny truncated table chunks
    score += min(len(chunk_content) // 100, 30)

    return score


def retrieve_10k_tables(
    ticker: str,
    fiscal_year: int,
    statement_type: Optional[str] = None,
    keyword_filter: Optional[str] = None,
    section_item: Optional[str] = "Item 8",
    limit: int = 1,
    db: Optional[Any] = None,
) -> List[TableChunkResult]:
    """
    Direct Python function retrieving audited Markdown tables from database.
    Ranks primary Consolidated Statements above subsidiary footnote/segment tables.
    """
    owns_db = False
    if db is None:
        db = SessionLocal()
        owns_db = True

    try:
        # Normalize statement type and GAAP signatures
        normalized_statement: Optional[str] = None
        signatures = None
        sig_clauses = []
        if statement_type:
            raw_key = statement_type.strip().lower().replace(" ", "_").replace("-", "_")
            normalized_statement = STATEMENT_TYPE_ALIASES.get(raw_key, raw_key)
            signatures = UNIVERSAL_STATEMENT_SIGNATURES.get(normalized_statement)
            if signatures:
                sig_clauses = [
                    DocumentChunk.content.ilike(f"%{sig}%") for sig in signatures
                ]

        def _tagged_statements(target_sec: Optional[str]):
            """Tables ingestion named as this statement by their iXBRL concepts (statement_tags) anywhere in the
            filing: the fullest first, a table in `target_sec` first on a tie (a weaker copy inside Item 8, such
            as a note carrying a few statement concepts, never beats the statement printed elsewhere)."""
            pairs = (
                db.query(DocumentChunk, Document)
                .join(Document, Document.id == DocumentChunk.document_id)
                .options(*(defer(column) for column in UNUSED_CHUNK_COLUMNS))
                .filter(
                    Document.ticker == ticker.strip().upper(),
                    Document.fiscal_year == fiscal_year,
                    Document.filing_type == ANNUAL_REPORT_FILING_TYPE,
                    DocumentChunk.chunk_type == "table",
                    DocumentChunk.metadata_["statement"].astext == normalized_statement,
                )
                .all()
            )
            in_section = lambda chunk: bool(target_sec) and target_sec.strip().lower() in (chunk.item or "").lower()
            pairs.sort(key=lambda pair: (
                -int((pair[0].metadata_ or {}).get("statement_score") or 0),
                not in_section(pair[0]),
                pair[0].chunk_index,
            ))
            return pairs[:limit]

        def _execute_query(target_sec: Optional[str]):
            # A table named as the statement at ingestion wins: captions vary by filer ("Sales and revenues",
            # "Operations / Investing / Financing"), the tagged concepts do not.
            if normalized_statement in TAGGED_STATEMENTS and not keyword_filter:
                tagged = _tagged_statements(target_sec)
                if tagged:
                    return tagged

            q = (
                db.query(DocumentChunk, Document)
                .join(Document, Document.id == DocumentChunk.document_id)
                .options(*(defer(column) for column in UNUSED_CHUNK_COLUMNS))
                .filter(
                    Document.ticker == ticker.strip().upper(),
                    Document.fiscal_year == fiscal_year,
                    Document.filing_type == ANNUAL_REPORT_FILING_TYPE,
                    DocumentChunk.chunk_type == "table",
                )
            )
            # 1. Section Scoping
            if target_sec:
                q = q.filter(DocumentChunk.item.ilike(f"%{target_sec.strip()}%"))

            # 2. Universal GAAP Statement Signature Matching
            if statement_type:
                if signatures:
                    q = q.filter(or_(*sig_clauses))
                else:
                    q = q.filter(DocumentChunk.content.ilike(f"%{statement_type}%"))

                # Exclude Index / TOC tables
                for pattern in INDEX_TABLE_PATTERNS:
                    q = q.filter(~DocumentChunk.content.ilike(pattern))

            # 3. Dynamic Keyword Filter
            if keyword_filter:
                kw = keyword_filter.strip()
                q = q.filter(
                    or_(
                        DocumentChunk.content.ilike(f"%{kw}%"),
                        DocumentChunk.sub_section.ilike(f"%{kw}%"),
                    )
                )

            if not normalized_statement:
                # A keyword search is cut in SQL: the financial statements item first (by its exact stored label,
                # so Item 1 never matches Item 1A), then document order, so a broad keyword neither loads every
                # match nor lets the MD&A tables crowd out the notes.
                financial_statements_first = case((DocumentChunk.item == FINANCIAL_STATEMENTS_ITEM, 0), else_=1)
                return q.order_by(financial_statements_first, DocumentChunk.chunk_index.asc()).limit(limit).all()

            # Score every candidate table to rank consolidated statements first
            candidate_chunks = q.order_by(DocumentChunk.chunk_index.asc()).all()
            if len(candidate_chunks) > 1:
                candidate_chunks.sort(
                    key=lambda pair: (
                        _score_statement_table(pair[0].content, normalized_statement),
                        -pair[0].chunk_index,
                    ),
                    reverse=True,
                )

            return candidate_chunks[:limit]

        results = _execute_query(section_item)
        if not results and section_item:
            logger.info(
                f"retrieve_10k_tables: 0 tables found in '{section_item}', "
                f"falling back across all items for {ticker} FY{fiscal_year}"
            )
            results = _execute_query(None)

        output: List[TableChunkResult] = []
        for chunk, doc in results:
            meta = chunk.metadata_ or {}
            output.append(
                TableChunkResult(
                    chunk_id=str(chunk.id),
                    document_id=str(doc.id),
                    ticker=doc.ticker,
                    fiscal_year=doc.fiscal_year,
                    item=chunk.item or "Item 8",
                    breadcrumb=chunk.breadcrumb,
                    sub_section=chunk.sub_section or meta.get("table_title"),
                    table_markdown=chunk.content,
                    statement_type=normalized_statement,
                    row_count=meta.get("row_count", 0),
                    column_count=meta.get("column_count", 0),
                )
            )

        logger.info(
            f"retrieve_10k_tables: found {len(output)} tables for {ticker} FY{fiscal_year} "
            f"(statement={statement_type}, item={section_item}, keyword={keyword_filter})"
        )
        return output

    finally:
        if owns_db:
            db.close()


def retrieve_multiyear_financial_series(
    ticker: str,
    statement_type: str = "income_statement",
    section_item: Optional[str] = "Item 8",
    limit: int = 5,
    db: Optional[Session] = None,
) -> List[TableChunkResult]:
    """
    Queries across ALL available 10-K filings in the database for a given ticker,
    ordered by fiscal_year DESC.
    
    Retrieves the primary statement for each distinct fiscal year available,
    implementing the 'Latest Filing Precedence Rule' enabling quantitative agents
    to inspect multi-year trends and audit retrospective restatements across consecutive filings.

    Args:
        ticker: Stock ticker symbol (e.g. 'AAPL').
        statement_type: Target statement type ('income_statement', 'balance_sheet', 'cash_flow').
        section_item: Target 10-K section (defaults to 'Item 8').
        limit: Maximum number of yearly statements to return.
        db: Optional SQLAlchemy session.

    Returns:
        List of TableChunkResult sorted chronologically backwards (newest filing first).
    """
    owns_db = False
    if db is None:
        db = SessionLocal()
        owns_db = True

    try:
        # Find all distinct fiscal years for this ticker in descending order
        year_records = (
            db.query(Document.fiscal_year)
            .filter(
                Document.ticker == ticker.strip().upper(),
                Document.filing_type == ANNUAL_REPORT_FILING_TYPE,
            )
            .distinct()
            .order_by(Document.fiscal_year.desc())
            .all()
        )
        available_years = [y[0] for y in year_records]

        output: List[TableChunkResult] = []
        for yr in available_years:
            yearly_tables = retrieve_10k_tables(
                ticker=ticker,
                fiscal_year=yr,
                statement_type=statement_type,
                section_item=section_item,
                limit=1,  # Pull the primary statement for this year
                db=db,
            )
            output.extend(yearly_tables)
            if len(output) >= limit:
                break

        logger.info(
            f"retrieve_multiyear_financial_series: retrieved {len(output)} yearly statements "
            f"for {ticker} across years {available_years}"
        )
        return output[:limit]

    finally:
        if owns_db:
            db.close()
