"""Checks the iXBRL fact reader against SEC companyfacts, filing by filing (same accession).

SEC companyfacts lists, per company, every us-gaap fact without dimensions it took from each filing. For one 10-K
(its accession) every such fact should be one our reader finds in the stored .htm, with the same concept, period, unit
and value; and every non-dimensional us-gaap fact we read should be one SEC lists. A miss is a reader bug to explain
before anything builds on the fact store.

No download: a filing whose SEC file is not cached is listed as not checked. Holdout filings are never checked here.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.facts.reader_check [--ticker AAPL]
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from app.services.ingestion.ixbrl_facts import Fact, FilingFacts, read_filing_facts


Key = Tuple[str, Optional[str], str, str]  # concept (no prefix), period start, period end, SEC unit


@dataclass
class ReaderCheck:
    sec_facts: int = 0
    sec_found: int = 0
    ours: int = 0
    ours_listed: int = 0
    misses: Counter = field(default_factory=Counter)  # kind -> count
    examples: List[str] = field(default_factory=list)


def sec_unit(measure: str) -> str:
    """A unit as SEC companyfacts names it: each measure without its prefix ("iso4217:USD/xbrli:shares" -> "USD/shares")."""
    return "/".join(part.split(":")[-1] for part in measure.split("/"))


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= max(abs(b) * 1e-9, 1e-6)


def our_keys(filing: FilingFacts) -> Dict[Key, Set[Tuple[float, Optional[int]]]]:
    """Our non-dimensional us-gaap facts with a value (and their decimals), by concept, period and unit."""
    keys: Dict[Key, Set[Tuple[float, Optional[int]]]] = {}
    for fact in filing.facts:
        if fact.value is None or not fact.concept.startswith("us-gaap:"):
            continue
        context = filing.contexts.get(fact.context_id)
        if context is None or context.dimensions:
            continue
        unit = sec_unit(filing.units.get(fact.unit_id, ""))
        start = None if context.start == context.end else context.start  # SEC lists a zero-length period as an instant
        keys.setdefault((fact.concept.split(":", 1)[1], start, context.end, unit), set()).add((fact.value, fact.decimals))
    return keys


def sec_keys(us_gaap: Dict, accession: str) -> Dict[Key, Set[float]]:
    """SEC's facts of that accession, by concept, period and unit."""
    keys: Dict[Key, Set[float]] = {}
    for concept, data in us_gaap.items():
        for unit, facts in data.get("units", {}).items():
            for fact in facts:
                if fact.get("accn") == accession:
                    keys.setdefault((concept, fact.get("start"), fact["end"], unit), set()).add(float(fact["val"]))
    return keys


def _rounded_copy(value: float, decimals: Optional[int], theirs: float) -> bool:
    """Our value is SEC's rounded at our stated precision (a figure repeated in the text as "$22.5 billion")."""
    return decimals is not None and abs(value - theirs) <= 0.5 * 10 ** (-decimals)


def compare(ours: Dict[Key, Set[Tuple[float, Optional[int]]]], sec: Dict[Key, Set[float]]) -> ReaderCheck:
    check = ReaderCheck()
    for key, values in sec.items():
        for value in values:
            check.sec_facts += 1
            if key not in ours:
                check.misses["SEC fact not read"] += 1
                check.examples.append(f"not read: {key}")
            elif any(_same(mine, value) for mine, _ in ours[key]):
                check.sec_found += 1
            else:
                check.misses["value differs"] += 1
                check.examples.append(f"value differs: {key} SEC {value:g} ours {sorted(v for v, _ in ours[key])}")
    for key, values in ours.items():
        check.ours += len(values)
        listed = sec.get(key, set())
        found = sum(1 for value, decimals in values
                    if any(_same(value, theirs) or _rounded_copy(value, decimals, theirs) for theirs in listed))
        check.ours_listed += found
        if found < len(values):
            check.misses["ours not listed by SEC"] += len(values) - found
            check.examples.append(f"ours not listed: {key} ours {sorted(v for v, _ in values)} SEC {sorted(listed)}")
    return check


def _filings(tickers: Optional[Iterable[str]]) -> List[Tuple[str, int, Path, str]]:
    from app.database import SessionLocal
    from app.models import Document
    from evals.ingest_eval_set import FILINGS_DIR, HOLDOUT

    db = SessionLocal()
    try:
        query = db.query(Document).filter(Document.filing_type == "10-K", Document.period_end_date.isnot(None))
        rows = [(d.ticker, d.fiscal_year, FILINGS_DIR / d.ticker / d.source_filename, d.period_end_date)
                for d in query.order_by(Document.ticker, Document.fiscal_year).all()]
    finally:
        db.close()
    wanted = {t.upper() for t in tickers} if tickers else None
    return [row for row in rows if row[0] not in HOLDOUT and (wanted is None or row[0] in wanted)]


def main() -> int:
    from evals.extraction.sec_xbrl import CACHE_DIR, original_filing, us_gaap_facts
    from evals.filing_cik import company_cik

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", action="append", help="limit to a ticker (repeatable)")
    parser.add_argument("--examples", type=int, default=3, help="misses to print per filing")
    args = parser.parse_args()

    total, not_checked = ReaderCheck(), []
    for ticker, fiscal_year, path, period_end in _filings(args.ticker):
        filer = company_cik(ticker, None, False)
        if not (CACHE_DIR / f"CIK{filer:010d}.json").exists():
            not_checked.append(f"{ticker} {fiscal_year}")
            continue
        us_gaap, _ = us_gaap_facts(ticker, None, company_cik=filer)
        accession = original_filing(us_gaap, period_end)
        if accession is None:
            not_checked.append(f"{ticker} {fiscal_year} (no 10-K for {period_end} in SEC file)")
            continue
        filing = read_filing_facts(path.read_text(encoding="utf-8", errors="ignore"))
        check = compare(our_keys(filing), sec_keys(us_gaap, accession))
        print(f"{ticker} {fiscal_year}: SEC facts found {check.sec_found}/{check.sec_facts}, ours listed by SEC "
              f"{check.ours_listed}/{check.ours}, unreadable {len(filing.unreadable)}"
              + (f", misses {dict(check.misses)}" if check.misses else ""))
        for example in check.examples[:args.examples]:
            print(f"    {example}")
        total.sec_facts += check.sec_facts
        total.sec_found += check.sec_found
        total.ours += check.ours
        total.ours_listed += check.ours_listed
        total.misses.update(check.misses)
    if total.sec_facts:
        print(f"\nAll: SEC facts found {total.sec_found}/{total.sec_facts} "
              f"({100 * total.sec_found / total.sec_facts:.2f}%), ours listed by SEC {total.ours_listed}/{total.ours} "
              f"({100 * total.ours_listed / max(total.ours, 1):.2f}%), misses {dict(total.misses)}")
    if not_checked:
        print(f"Not checked (SEC file not cached): {', '.join(not_checked)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
