"""Compares the Financial Auditor's extracted fields for one filing with the SEC's XBRL answer key.

For every field in every group, reads the value our extraction produces from the ingested 10-K and the
fact the company tagged for the same period end, and prints both with the signed difference and its band
(PASS / MINOR / MAJOR / CRITICAL, or NO KEY when the SEC has no fact under the field's tags). Each FAIL
also says where the SEC value sits in the stored filing (IN TABLE / IN TEXT ONLY / NOT STORED).

The SEC files are cached under evals/.cache/sec/ after the first download; --refresh-sec downloads them again.
SEC_USER_AGENT is needed only when a file is downloaded.

Usage (inside the backend container):
    docker exec -e SEC_USER_AGENT="Your Name you@example.com" finance_agent \
        python -m evals.extraction.run --ticker AAPL --fiscal-year 2025 [--refresh-sec]
"""

import argparse
import os
from typing import List, Optional, Tuple

from app.agents.specialized.financial_auditor.context.extract import (
    ExtractionResult,
    build_statement_grids,
    extract_audit_inputs,
)
from app.agents.specialized.financial_auditor.context.fetch import fetch_statement_tables
from app.database import SessionLocal
from app.models import Document, DocumentChunk
from evals.extraction.compare import Band, grade
from evals.extraction.diagnose import Location, StoredChunk, diagnose, summary
from evals.extraction.field import SecAnswer, XbrlField
from evals.extraction.free_cash_flow import fields as free_cash_flow
from evals.extraction.sec_xbrl import sec_answer, us_gaap_facts
from evals.extraction.valuation_bridge import fields as valuation_bridge
from evals.extraction.valuation_bridge.per_share_impact import Impact, per_share_impact
from evals.extraction.working_capital_and_returns import fields as working_capital_and_returns

GROUPS = {
    "valuation_bridge": valuation_bridge.FIELDS,
    "free_cash_flow": free_cash_flow.FIELDS,
    "working_capital_and_returns": working_capital_and_returns.FIELDS,
}


def _target_filing(ticker: str, fiscal_year: int) -> Tuple[str, List[StoredChunk]]:
    """The ingested 10-K's period end date and every chunk stored for it (tables and narrative)."""
    db = SessionLocal()
    try:
        doc = (
            db.query(Document)
            .filter(Document.ticker == ticker, Document.fiscal_year == fiscal_year, Document.filing_type == "10-K")
            .first()
        )
        if doc is None or not doc.period_end_date:
            raise SystemExit(f"No ingested 10-K with a period end date for {ticker} FY{fiscal_year}.")
        chunks = [
            StoredChunk(c.id, c.chunk_index, c.item, c.chunk_type, c.content)
            for c in db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).order_by(DocumentChunk.chunk_index)
        ]
        return doc.period_end_date, chunks
    finally:
        db.close()


def our_extraction(ticker: str, fiscal_year: int) -> ExtractionResult:
    """The filing's fields in millions ($ or shares), extracted exactly as the Financial Auditor does it."""
    tables = fetch_statement_tables(ticker, fiscal_year, [fiscal_year])
    return extract_audit_inputs(build_statement_grids(tables), fiscal_year)


def _sec_facts_used(field: XbrlField, answer: Optional[SecAnswer]) -> str:
    if answer is None:
        looked_for = ", ".join(field.tags) if field.tags else "the tags its recipe reads"
        return f"  {field.name}: no SEC fact under {looked_for}"
    if not answer.terms:
        return f"  {field.name}: {answer.value:,.1f} ({answer.note})"
    terms = " ".join(
        f"{'+' if sign > 0 else '-'} {fact.tag} {fact.value:,.1f}" for sign, fact in answer.terms
    ).lstrip("+ ")
    filings = sorted({f"{fact.accession} filed {fact.filed}" for _, fact in answer.terms})
    return f"  {field.name}: {terms}  ({'; '.join(filings)})"


def _where(field_name: str, locations: Tuple[Location, ...]) -> str:
    lines = [f"  {field_name}: {summary(locations)}"]
    for location in locations:
        found = location.best
        if found is None:
            at = "no stored chunk prints it"
        else:
            kind = "row" if found.in_table else "text"
            at = f'{found.chunk.item or "no item"}, chunk {found.chunk.chunk_index} ({found.chunk.chunk_id[:8]}), {kind} "{found.label}"'
            if location.other_hits:
                at += f" (+{location.other_hits} other hit{'s' if location.other_hits > 1 else ''})"
        lines.append(f"    {location.name} {location.value:,.1f}: {location.where.value}  {at}")
    return "\n".join(lines)


def _musd(value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:+,.1f}" if signed else f"{value:,.1f}"


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:+.2f}%"


def _impact(impact: Optional[Impact]) -> str:
    if impact is None:
        return "-"
    if impact.usd_per_share is not None:
        sign = "-" if impact.usd_per_share < 0 else "+"
        return f"{sign}${abs(impact.usd_per_share):,.2f}"
    return _pct(impact.pct_of_fair_value)


def _print_table(header: list, rows: list) -> None:
    """Field rows under a header; a one-cell row is a group title. Numbers are right-aligned."""
    table = [header] + [row for row in rows if len(row) > 1]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]

    def line(row: list) -> str:
        cells = [row[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(row[1:-1], widths[1:-1])]
        return "  ".join(cells + [row[-1]])

    print(line(header))
    for row in rows:
        print(row[0] if len(row) == 1 else line(row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--fiscal-year", type=int, required=True)
    parser.add_argument("--refresh-sec", action="store_true", help="download the SEC files again instead of reading the cache")
    args = parser.parse_args()

    ticker = args.ticker.upper()
    period_end, chunks = _target_filing(ticker, args.fiscal_year)
    extraction = our_extraction(ticker, args.fiscal_year)
    # The Auditor keeps some year-long values (weighted diluted shares) with the balance sheet; the keys never overlap.
    ours_by_name = {**extraction.annual.get(args.fiscal_year, {}), **extraction.balance.get(args.fiscal_year, {})}
    us_gaap, downloaded_on = us_gaap_facts(ticker, os.getenv("SEC_USER_AGENT"), refresh=args.refresh_sec)

    print(f"SEC answer key downloaded {downloaded_on.isoformat()} (--refresh-sec to download again)")
    print(f"{ticker} FY{args.fiscal_year} (period end {period_end}), in millions ($ unless marked shares)")

    checked = []
    for group, fields in GROUPS.items():
        for field in fields:
            answer = sec_answer(us_gaap, field, period_end)
            checked.append((group, field, field.our_value(ours_by_name), answer))
    ours_values = {field.name: ours for _, field, ours, _ in checked}
    sec_values = {field.name: answer.value if answer else None for _, field, _, answer in checked}

    rows, sources, wheres, last_group = [], [], [], None
    for group, field, ours, answer in checked:
        if group != last_group:
            rows.append([f"[{group}]"])
            last_group = group
        sec = sec_values[field.name]
        result = grade(ours, sec)
        band = result.band.value + (f" ({result.reason})" if result.reason else "")
        impact = per_share_impact(field.name, ours, sec, ours_values, sec_values)
        where = "-"
        # A SEC value of 0 has nothing to search for: every dash in the filing would match it.
        if result.band not in (Band.PASS, Band.NO_KEY) and sec:
            locations = diagnose(field.name, answer, chunks)
            where = summary(locations)
            wheres.append(_where(field.name, locations))
        rows.append([
            field.name + ("" if field.unit == "USD" else f" ({field.unit})"), _musd(ours), _musd(sec),
            _musd(result.diff_musd, signed=True), _pct(result.diff_pct), _impact(impact), where, band,
        ])
        sources.append(_sec_facts_used(field, answer))

    print()
    _print_table(["field", "ours", "SEC", "diff", "% diff", "FV/share", "where", "band"], rows)
    print("FV/share: how much the error moves our fair value per share (+ = too high); $ for balances, % for share counts.")
    print("where (FAILs only): IN TABLE = a stored table row prints the SEC value, extraction misread it;")
    print("  IN TEXT ONLY = only note text prints it; NOT STORED = no stored chunk does (ingestion, or never printed).")
    if wheres:
        print()
        print("Where each FAIL breaks (the SEC value searched in the filing's stored chunks):")
        print("\n".join(wheres))
    print()
    print("SEC facts used:")
    print("\n".join(sources))


if __name__ == "__main__":
    main()
