"""The SEC's XBRL answer key: every filer's tagged numbers, published at data.sec.gov (`companyfacts`).

The SEC requires a User-Agent naming who is calling ("Name email@example.com").
"""

from datetime import date
from typing import Any, Dict, List, Optional

import requests

from evals.extraction.field import XbrlField

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# An annual fact spans about a year; 52/53-week fiscal years land between these bounds.
ANNUAL_DAYS = (350, 380)


def _sec_get(url: str, user_agent: str) -> Dict[str, Any]:
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    return response.json()


def _cik(ticker: str, user_agent: str) -> int:
    for entry in _sec_get(TICKERS_URL, user_agent).values():
        if entry["ticker"].upper() == ticker:
            return int(entry["cik_str"])
    raise SystemExit(f"{ticker} is not in the SEC ticker list.")


def us_gaap_facts(ticker: str, user_agent: str) -> Dict[str, Any]:
    """Every us-gaap fact the company has filed, keyed by tag."""
    company = _sec_get(COMPANY_FACTS_URL.format(cik=_cik(ticker, user_agent)), user_agent)
    return company.get("facts", {}).get("us-gaap", {})


def _annual_facts(facts: List[Dict[str, Any]], period_end: str) -> List[Dict[str, Any]]:
    matches = []
    for fact in facts:
        if fact.get("end") != period_end or not fact.get("start") or not fact.get("form", "").startswith("10-K"):
            continue
        days = (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
        if ANNUAL_DAYS[0] <= days <= ANNUAL_DAYS[1]:
            matches.append(fact)
    return matches


def annual_fact(us_gaap: Dict[str, Any], field: XbrlField, period_end: str) -> Optional[Dict[str, Any]]:
    """The field's annual fact for the fiscal year ending on `period_end`, in $ millions, with its tag."""
    for tag in field.tags:
        facts = _annual_facts(us_gaap.get(tag, {}).get("units", {}).get("USD", []), period_end)
        if facts:
            # The same period is repeated in later 10-Ks as a comparative; the latest filing holds any restatement.
            fact = max(facts, key=lambda f: f.get("filed", ""))
            return {"tag": tag, "value": fact["val"] / 1_000_000, "accession": fact.get("accn"), "filed": fact.get("filed")}
    return None
