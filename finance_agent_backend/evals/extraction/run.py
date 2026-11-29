"""Compares the Financial Auditor's extracted fields for one filing with the SEC's XBRL answer key.

For every field in every group, reads the value our extraction produces from the ingested 10-K and the
fact the company tagged for the same period end, and prints both with their percent difference.

The SEC files are cached under evals/.cache/sec/ after the first download; --refresh-sec downloads them again.
SEC_USER_AGENT is needed only when a file is downloaded.

Usage (inside the backend container):
    docker exec -e SEC_USER_AGENT="Your Name you@example.com" finance_agent \
        python -m evals.extraction.run --ticker AAPL --fiscal-year 2025 [--refresh-sec]
"""

import argparse
import os

from app.agents.specialized.financial_auditor.context.extract import (
    ExtractionResult,
    build_statement_grids,
    extract_audit_inputs,
    percent_difference,
)
from app.agents.specialized.financial_auditor.context.fetch import fetch_statement_tables
from app.database import SessionLocal
from app.models import Document
from evals.extraction.free_cash_flow import fields as free_cash_flow
from evals.extraction.sec_xbrl import annual_fact, us_gaap_facts

GROUPS = {
    "free_cash_flow": free_cash_flow.FIELDS,
}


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


def our_extraction(ticker: str, fiscal_year: int) -> ExtractionResult:
    """The filing's fields in $ millions, extracted exactly as the Financial Auditor does it."""
    tables = fetch_statement_tables(ticker, fiscal_year, [fiscal_year])
    return extract_audit_inputs(build_statement_grids(tables), fiscal_year)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--fiscal-year", type=int, required=True)
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC files again instead of reading the cache")
    args = parser.parse_args()

    ticker = args.ticker.upper()
    period_end = _filing_period_end(ticker, args.fiscal_year)
    ours_by_field = our_extraction(ticker, args.fiscal_year).annual.get(args.fiscal_year, {})
    us_gaap, downloaded_on = us_gaap_facts(ticker, os.getenv("SEC_USER_AGENT"), refresh=args.refresh_sec)

    print(f"SEC answer key downloaded {downloaded_on.isoformat()} (--refresh-sec to download again)")

    for fields in GROUPS.values():
        for field in fields:
            ours = ours_by_field.get(field.name)
            sec = annual_fact(us_gaap, field, period_end)

            print(f"{ticker} FY{args.fiscal_year} (period end {period_end}), {field.name} in $ millions")
            print(f"  ours: {ours:,.1f}" if ours is not None else "  ours: not extracted")
            if sec is None:
                print(f"  sec:  no annual fact under {', '.join(field.tags)}")
            else:
                print(f"  sec:  {sec['value']:,.1f}  ({sec['tag']}, accession {sec['accession']}, filed {sec['filed']})")
            if ours is not None and sec is not None:
                print(f"  diff: {percent_difference(ours, sec['value']):.3f}%")


if __name__ == "__main__":
    main()
