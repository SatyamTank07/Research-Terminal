"""The input a key reviewer reads for one filing: the printed tables with the tags stripped, and, in a separate file, the
values the SEC tag recipes give (when the SEC file is cached or SEC_USER_AGENT allows a download; otherwise the reviewer
works from the filing alone and the recipe file says so).

The reviewer (a fresh agent per filing, following `answer_key/README.md`) reads the tables first and only then opens the
recipe file to compare, so its reading is not anchored on the tags. A table is kept when any number in it carries a tag a
graded field or a recipe looks at (the statements and the notes that hold debt, leases, investments, shares and
stock compensation); the tags are then removed, so what the reviewer sees is what a reader of the 10-K sees.

Usage (inside the backend container; SEC_USER_AGENT is needed when an SEC file is not cached yet):
    docker exec -e SEC_USER_AGENT="Name email" research_terminal_backend python -m evals.extraction.key_inputs --holdout
    docker exec -e SEC_USER_AGENT="Name email" research_terminal_backend python -m evals.extraction.key_inputs --ticker AAPL --fiscal-year 2026 --out /tmp/k

A holdout run writes to `data/sealed/inputs/` (gitignored, never opened by the session) and prints counts only.
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from bs4 import BeautifulSoup

from evals.extraction.filing_check import GROUPS
from evals.extraction.sealed_key import SEALED_DIR
from evals.extraction.sec_xbrl import CACHE_DIR, original_filing, sec_answer, us_gaap_facts

MAX_TABLE_CHARS = 12_000
TITLE_CHARS = 200

# Tags the recipes read besides the fields' own, and the lines a reviewer needs to settle a field (finance leases inside
# debt, issued and treasury shares, investments the notes break down by line, receivables before allowances, interest
# and stock compensation in the notes). Figures the notes give only in sentences are not here: the reviewer searches
# the filing itself for those.
EXTRA_TAGS = (
    "DebtCurrent", "CommercialPaper", "ShortTermBorrowings", "OtherShortTermBorrowings", "LongTermDebtCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent", "LongTermDebtNoncurrent", "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligations", "LongTermNotesPayable", "FinanceLeaseLiabilityCurrent",
    "FinanceLeaseLiabilityNoncurrent", "FinanceLeaseLiability", "MarketableSecuritiesCurrent", "ShortTermInvestments",
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "MarketableSecuritiesNoncurrent",
    "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent", "LongTermInvestments", "MinorityInterest",
    "RedeemableNoncontrollingInterestEquityCarryingAmount",
    "TemporaryEquityCarryingAmountAttributableToNoncontrollingInterest",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "Depreciation",
    "AmortizationOfIntangibleAssets", "CommonStockSharesIssued", "TreasuryStockCommonShares", "TreasuryStockShares",
    "InterestExpenseDebt", "InterestExpenseNonoperating", "ShareBasedCompensation",
    "AllocatedShareBasedCompensationExpense", "Revenues", "PaymentsToAcquireProductiveAssets",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "RestrictedCash", "EquitySecuritiesFvNi",
    "EquitySecuritiesFvNiCurrentAndNoncurrent", "AvailableForSaleSecuritiesDebtSecurities",
    "DebtSecuritiesAvailableForSaleExcludingAccruedInterest", "OtherLongTermInvestments",
    "AccountsReceivableGrossCurrent", "AllowanceForDoubtfulAccountsReceivableCurrent",
)

_HEADER = re.compile(r"<ix:header>.*?</ix:header>", re.DOTALL | re.IGNORECASE)
_DROPPED_CELLS = {"$", ")", "%"}


def wanted_tags() -> frozenset:
    return frozenset({tag for fields in GROUPS.values() for field in fields for tag in field.tags} | set(EXTRA_TAGS))


def _concepts(table) -> set:
    """The local names (no prefix) of the tagged numbers in a table."""
    facts = table.find_all(lambda tag: tag.name is not None and tag.name.lower() == "ix:nonfraction")
    return {fact.get("name", "").split(":")[-1] for fact in facts}


def _table_text(table) -> str:
    lines = []
    for row in table.find_all("tr"):
        cells = [" ".join(cell.get_text(" ", strip=True).split()) for cell in row.find_all(["td", "th"])]
        cells = [cell for cell in cells if cell and cell not in _DROPPED_CELLS]
        if cells:
            lines.append(" | ".join(cells))
    text = "\n".join(lines)
    return text if len(text) <= MAX_TABLE_CHARS else text[:MAX_TABLE_CHARS] + "\n[... table cut ...]"


def _title_before(table) -> str:
    texts: List[str] = []
    for piece in table.find_all_previous(string=True, limit=40):
        text = " ".join(piece.split())
        if text:
            texts.append(text)
        if len(" ".join(texts)) > TITLE_CHARS:
            break
    return " ".join(reversed(texts))[-TITLE_CHARS:]


def printed_tables(html: str, tags: Iterable[str]) -> List[str]:
    """Every table holding a number tagged with one of `tags`, as untagged text with the words just above it."""
    wanted = frozenset(tags)
    soup = BeautifulSoup(_HEADER.sub(" ", html), "lxml")
    blocks = []
    for table in soup.find_all("table"):
        if not _concepts(table) & wanted:
            continue
        text = _table_text(table)
        if text:
            blocks.append(f'### Table {len(blocks) + 1}  (text just above it: "{_title_before(table)}")\n\n{text}')
    return blocks


def input_markdown(ticker: str, fiscal_year: int, period_end: str, tables: List[str]) -> str:
    fields = "\n".join(
        f"- **{field.name}** ({'shares, in millions' if field.unit == 'shares' else 'US$ millions'}; "
        f"{'for the fiscal year' if field.kind.value == 'period' else 'at the fiscal year-end date'}): {field.definition}"
        for fields_ in GROUPS.values() for field in fields_)
    return (f"# {ticker} 10-K, fiscal year {fiscal_year} ending {period_end}\n\n"
            f"Read every field for the fiscal year ending **{period_end}** (the column for that year). The field rules "
            f"are in evals/extraction/answer_key/README.md.\n\n## Fields\n\n{fields}\n\n"
            f"## Printed tables from the filing (tags removed)\n\n" + "\n\n".join(tables) + "\n")


def recipe_values(us_gaap: Dict, period_end: str) -> Dict[str, Optional[dict]]:
    """Per field, the recipe's value and the tags it adds up (None when no tag holds it), from the year's original 10-K."""
    accession = original_filing(us_gaap, period_end)
    out: Dict[str, Optional[dict]] = {}
    for fields in GROUPS.values():
        for field in fields:
            answer = sec_answer(us_gaap, field, period_end, accession)
            out[field.name] = None if answer is None else {
                "value": answer.value,
                "basis": " ".join(f"{'+' if sign > 0 else '-'} {fact.tag} {fact.value:g}"
                                  for sign, fact in answer.terms).lstrip("+ ") or answer.note,
            }
    return out


def _stored_filing(ticker: str, fiscal_year: int) -> Tuple[Path, str]:
    from app.database import SessionLocal
    from app.models import Document
    from evals.ingest_eval_set import FILINGS_DIR

    db = SessionLocal()
    try:
        doc = (db.query(Document)
               .filter(Document.ticker == ticker, Document.fiscal_year == fiscal_year, Document.filing_type == "10-K")
               .first())
        if doc is None or not doc.period_end_date:
            raise SystemExit(f"No ingested 10-K with a period end date for {ticker} {fiscal_year}.")
        return FILINGS_DIR / ticker / doc.source_filename, doc.period_end_date
    finally:
        db.close()


def write_inputs(ticker: str, fiscal_year: int, out_dir: Path, user_agent: Optional[str]) -> int:
    """Writes `<T>_<FY>.md` (tables) and `<T>_<FY>_recipes.json` into `out_dir`; returns the number of tables kept.
    The recipes are None when the SEC file is neither cached nor downloadable (no SEC_USER_AGENT)."""
    from evals.filing_cik import company_cik

    html_path, period_end = _stored_filing(ticker, fiscal_year)
    tables = printed_tables(html_path.read_text(encoding="utf-8", errors="ignore"), wanted_tags())
    filer = company_cik(ticker, user_agent, False)
    recipes = None
    if user_agent or (CACHE_DIR / f"CIK{filer:010d}.json").exists():
        us_gaap, _ = us_gaap_facts(ticker, user_agent, company_cik=filer)
        recipes = recipe_values(us_gaap, period_end)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{ticker}_{fiscal_year}.md").write_text(input_markdown(ticker, fiscal_year, period_end, tables),
                                                        encoding="utf-8")
    (out_dir / f"{ticker}_{fiscal_year}_recipes.json").write_text(
        json.dumps({"ticker": ticker, "fiscal_year": fiscal_year, "period_end": period_end,
                    "recipes": recipes,
                    "note": "" if recipes is not None else "SEC file not available: no recipe values, read the filing"},
                   indent=1) + "\n", encoding="utf-8")
    return len(tables)


def main() -> int:
    from evals.extraction.filing_check import ingested_10ks
    from evals.ingest_eval_set import HOLDOUT

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--holdout", action="store_true", help="every holdout filing, into data/sealed/inputs (counts only)")
    parser.add_argument("--ticker")
    parser.add_argument("--fiscal-year", type=int)
    parser.add_argument("--out", type=Path, help="folder for a --ticker run")
    args = parser.parse_args()
    user_agent = os.getenv("SEC_USER_AGENT")
    if args.holdout:
        filings = [(t, fy) for t, fy in ingested_10ks() if t in HOLDOUT]
        kept = [write_inputs(t, fy, SEALED_DIR / "inputs", user_agent) for t, fy in filings]
        print(f"Wrote reviewer inputs for {len(filings)} holdout filings ({sum(kept)} tables) into {SEALED_DIR / 'inputs'}")
        return 0
    if not (args.ticker and args.fiscal_year and args.out):
        parser.error("pass --holdout, or --ticker, --fiscal-year and --out")
    if args.ticker.upper() in HOLDOUT:
        parser.error("a holdout filing's inputs go only to the sealed folder: use --holdout")
    count = write_inputs(args.ticker.upper(), args.fiscal_year, args.out, user_agent)
    print(f"Wrote {count} tables for {args.ticker.upper()} {args.fiscal_year} into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
