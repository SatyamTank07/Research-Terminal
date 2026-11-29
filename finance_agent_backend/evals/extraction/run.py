"""Compares the Financial Auditor's extracted revenue for one filing with the SEC's XBRL answer key.

Reads the revenue our extraction produces from the ingested 10-K and the annual revenue fact the company
tagged for the same period end, and prints both with their percent difference.

Usage (inside the backend container):
    docker exec -e SEC_USER_AGENT="Your Name you@example.com" finance_agent \
        python -m evals.extraction.run --ticker AAPL --fiscal-year 2025
"""

import argparse
import os
from typing import Optional

from app.agents.specialized.financial_auditor.context.extract import (
    build_statement_grids,
    extract_audit_inputs,
    percent_difference,
)
from app.agents.specialized.financial_auditor.context.fetch import fetch_statement_tables
from app.database import SessionLocal
from app.models import Document
from evals.extraction.free_cash_flow.fields import REVENUE_TAGS
from evals.extraction.sec_xbrl import sec_annual_fact


def _filing_period_end(ticker: str, fiscal_year: int) -> str:
    db = SessionLocal()
    try:
        doc = (
            db.query(Document)
            .filter(Document.ticker == ticker, Document.fiscal_year == fiscal_year, Document.filing_type == "10-K")
            .first()
        )
    finally:
        db.close()
    if doc is None or not doc.period_end_date:
        raise SystemExit(f"No ingested 10-K with a period end date for {ticker} FY{fiscal_year}.")
    return doc.period_end_date


def our_revenue(ticker: str, fiscal_year: int) -> Optional[float]:
    """Revenue in $ millions, extracted exactly as the Financial Auditor does it."""
    tables = fetch_statement_tables(ticker, fiscal_year, [fiscal_year])
    extraction = extract_audit_inputs(build_statement_grids(tables), fiscal_year)
    return extraction.annual.get(fiscal_year, {}).get("revenue")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--fiscal-year", type=int, required=True)
    args = parser.parse_args()

    user_agent = os.getenv("SEC_USER_AGENT")
    if not user_agent:
        raise SystemExit('Set SEC_USER_AGENT, e.g. "Your Name you@example.com" (the SEC rejects anonymous calls).')

    ticker = args.ticker.upper()
    period_end = _filing_period_end(ticker, args.fiscal_year)
    ours = our_revenue(ticker, args.fiscal_year)
    sec = sec_annual_fact(ticker, REVENUE_TAGS, period_end, user_agent)

    print(f"{ticker} FY{args.fiscal_year} (period end {period_end}), revenue in $ millions")
    print(f"  ours: {ours:,.1f}" if ours is not None else "  ours: not extracted")
    if sec is None:
        print(f"  sec:  no annual fact under {', '.join(REVENUE_TAGS)}")
    else:
        print(f"  sec:  {sec['value']:,.1f}  ({sec['tag']}, accession {sec['accession']}, filed {sec['filed']})")
    if ours is not None and sec is not None:
        print(f"  diff: {percent_difference(ours, sec['value']):.3f}%")


if __name__ == "__main__":
    main()
