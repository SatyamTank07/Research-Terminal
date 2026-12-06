"""The SEC's XBRL answer key: every filer's tagged numbers, published at data.sec.gov (`companyfacts`).

Each SEC file is downloaded once and kept on disk, so the answer key changes only when a run asks for a
refresh. The SEC requires a User-Agent naming who is calling ("Name email@example.com") on every download.
"""

import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from evals.extraction.field import FieldKind, SecAnswer, SecFact, XbrlField

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "sec"

# An annual fact spans about a year; 52/53-week fiscal years land between these bounds.
ANNUAL_DAYS = (350, 380)


def sec_get(url: str, cache_name: str, user_agent: Optional[str], refresh: bool) -> Tuple[Dict[str, Any], date]:
    """The SEC file and the day it was downloaded, from the disk cache unless `refresh` or not cached yet."""
    path = CACHE_DIR / cache_name
    if refresh or not path.exists():
        if not user_agent:
            raise SystemExit('Set SEC_USER_AGENT, e.g. "Your Name you@example.com" (the SEC rejects anonymous calls).')
        response = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
        response.raise_for_status()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Write then rename, so a download cut off halfway never leaves a broken file in the cache.
        partial = path.with_suffix(".partial")
        partial.write_bytes(response.content)
        partial.replace(path)
    return json.loads(path.read_text(encoding="utf-8")), date.fromtimestamp(path.stat().st_mtime)


def cik(ticker: str, user_agent: Optional[str], refresh: bool) -> int:
    tickers, _ = sec_get(TICKERS_URL, "company_tickers.json", user_agent, refresh)
    for entry in tickers.values():
        if entry["ticker"].upper() == ticker:
            return int(entry["cik_str"])
    raise SystemExit(f"{ticker} is not in the SEC ticker list.")


def us_gaap_facts(ticker: str, user_agent: Optional[str], refresh: bool = False,
                  company_cik: Optional[int] = None) -> Tuple[Dict[str, Any], date]:
    """Every us-gaap fact the company has filed, keyed by tag, and the day the SEC file was downloaded; read under
    `company_cik` (the filing's own, evals.filing_cik) when given, else the ticker's."""
    if company_cik is None:
        company_cik = cik(ticker, user_agent, refresh)
    company, downloaded_on = sec_get(COMPANY_FACTS_URL.format(cik=company_cik), f"CIK{company_cik:010d}.json", user_agent, refresh)
    return company.get("facts", {}).get("us-gaap", {}), downloaded_on


def _matching_facts(facts: List[Dict[str, Any]], kind: FieldKind, period_end: str) -> List[Dict[str, Any]]:
    """10-K facts for the fiscal year ending on `period_end`: a year-long span, or a balance on that day."""
    matches = []
    for fact in facts:
        if fact.get("end") != period_end or not fact.get("form", "").startswith("10-K"):
            continue
        if kind is FieldKind.POINT_IN_TIME:
            if not fact.get("start"):
                matches.append(fact)
            continue
        if not fact.get("start"):
            continue
        days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
        if ANNUAL_DAYS[0] <= days <= ANNUAL_DAYS[1]:
            matches.append(fact)
    return matches


def original_filing(us_gaap: Dict[str, Any], period_end: str) -> Optional[str]:
    """The accession of the first 10-K filed for the fiscal year ending on `period_end`: the year as originally reported.

    Later 10-Ks repeat the year as a comparative, sometimes restated; our extraction reads the year's own filing, so its
    answer key comes from that filing too (restatements are the Financial Auditor's cross-filing check).
    """
    first: Optional[Dict[str, Any]] = None
    for concept in us_gaap.values():
        for facts in concept.get("units", {}).values():
            for fact in facts:
                if fact.get("end") != period_end or not fact.get("form", "").startswith("10-K"):
                    continue
                if first is None or fact.get("filed", "") < first.get("filed", ""):
                    first = fact
    return first.get("accn") if first else None


def sec_fact(
    us_gaap: Dict[str, Any], tag: str, kind: FieldKind, period_end: str, accession: Optional[str], unit: str = "USD"
) -> Optional[SecFact]:
    """One tag's fact for the fiscal year ending on `period_end`, filed in the 10-K `accession`, in millions of `unit`."""
    facts = _matching_facts(us_gaap.get(tag, {}).get("units", {}).get(unit, []), kind, period_end)
    facts = [f for f in facts if f.get("accn") == accession]
    if not facts:
        return None
    fact = facts[0]
    return SecFact(tag=tag, value=fact["val"] / 1_000_000, accession=fact.get("accn"), filed=fact.get("filed"))


def sec_answer(
    us_gaap: Dict[str, Any], field: XbrlField, period_end: str, accession: Optional[str] = None
) -> Optional[SecAnswer]:
    """The field's answer-key value for the fiscal year ending on `period_end`: its recipe, else its first tag found.

    Every fact comes from one 10-K, `accession`, by default the year's original filing (`original_filing`).
    """
    if accession is None:
        accession = original_filing(us_gaap, period_end)

    def lookup(tag: str) -> Optional[SecFact]:
        return sec_fact(us_gaap, tag, field.kind, period_end, accession, field.unit)

    if field.recipe is not None:
        return field.recipe(lookup)
    for tag in field.tags:
        fact = lookup(tag)
        if fact is not None:
            return SecAnswer(value=fact.value, terms=((1, fact),))
    return None
