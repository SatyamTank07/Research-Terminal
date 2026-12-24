"""Fiscal-year anchor precedence: the year typed, the year said in words, session year on a follow-up, latest year."""

import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional

from app.agents.specialized.supervisor.modules.company_resolution import names_entity
from app.agents.specialized.supervisor.modules.filing_resolution.schema import (
    FilingChoice,
    RequestedYear,
    YearReference,
)

logger = logging.getLogger("finance_agent.agents.supervisor")

_EXPLICIT_YEAR = re.compile(r"\b(?:fy|fiscal(?:\s+year)?)\s*'?(\d{4}|\d{2})\b", re.IGNORECASE)
_BARE_YEAR = re.compile(r"(?<![$€£\d.,])\b((?:19|20)\d{2})\b(?![.,]\d|\s*(?:%|dollars?\b|usd\b))", re.IGNORECASE)  # not "$2000"

_YEAR_WORDS = re.compile(
    r"\b(?:year|last|latest|newest|newer|recent|current|previous|prior|preceding|before|earlier|older|ago)\b", re.IGNORECASE)


def years_typed(text: str) -> List[int]:
    """The filing years the user typed: 'FY2023' / 'fiscal 2023' / "FY'23" first, then bare years.

    A later year is how far to forecast ("out to 2031"), not a filing. Next year counts only as a fiscal year, because
    some companies close fiscal 2027 in January 2027.
    """
    this_year = date.today().year
    explicit = [int(raw) if len(raw) == 4 else 2000 + int(raw) for raw in _EXPLICIT_YEAR.findall(text or "")]
    bare = [int(raw) for raw in _BARE_YEAR.findall(text or "")]
    found = [year for year in explicit if year <= this_year + 1] + [year for year in bare if year <= this_year]
    return list(dict.fromkeys(found))


def typed_filing_year(text: str, judged: Optional[int] = None) -> Optional[int]:
    """The one filing year of the message: the judge's pick when the user typed it, else the first one typed."""
    years = years_typed(text)
    return judged if judged in years else next(iter(years), None)


def may_say_a_year(text: str) -> bool:
    """True when the message has a word that can point to a year: worth a call that reads it."""
    return bool(_YEAR_WORDS.search(text or ""))


def year_meant(reference: Optional[YearReference], newest: int, in_use: Optional[int]) -> Optional[int]:
    """The fiscal year the words point to; None when they ask for none.

    "Last year" is the newest 10-K, whatever month the company closes its year in, so one year back from today is too."""
    if reference is None or reference.counted_from == "none":
        return None
    if reference.counted_from == "today":
        return newest if reference.years_back <= 1 else min(newest, date.today().year - reference.years_back)
    start = in_use if reference.counted_from == "in_use" and in_use else newest
    return start - reference.years_back


def resolve_requested_year(
    year: Optional[int], user_query: str, ticker: str, session: Dict[str, Any], newest: int, misread: bool = False,
) -> RequestedYear:
    """`year`: the one the user asked for, if any. Without it, a follow-up about the active company that does not name
    the company keeps the session's fiscal year instead of jumping to the latest filing. `misread`: the message may
    have asked for a year and we could not read it, so the user is told which one is used."""
    if year:
        return RequestedYear(year=year, note=None)
    session_ticker = (session.get("active_ticker") or "").upper() or None
    if (
        ticker.upper() == session_ticker
        and session.get("active_fiscal_year")
        and not names_entity(user_query, session_ticker, session.get("active_company"))
    ):
        year = int(session["active_fiscal_year"])
    if misread:
        return RequestedYear(year, f"Used the FY{year or newest} filing: I could not tell which year you meant.")
    return RequestedYear(year, f"Continuing with the FY{year} filing from earlier in the conversation." if year else None)


def choose_filing_year(ticker: str, requested_year: Optional[int], available_years: List[int]) -> FilingChoice:
    """The requested year when ingested, else the latest audited year (flagged as substituted); no request (or a
    year 0) means the latest."""
    if not requested_year:
        return FilingChoice(year_requested=None, fiscal_year=available_years[0], year_substituted=False)
    if requested_year in available_years:
        return FilingChoice(year_requested=requested_year, fiscal_year=requested_year, year_substituted=False)
    target_year = available_years[0]
    logger.warning(
        f"Requested filing FY{requested_year} for '{(ticker or '').strip().upper()}' not found in database. "
        f"Substituted with latest audited filing FY{target_year} (year_substituted=True)."
    )
    return FilingChoice(year_requested=requested_year, fiscal_year=target_year, year_substituted=True)


def explain_missing_filing(reason: str) -> str:
    """Reply when the catalog holds no usable 10-K; `reason` already lists the ingested tickers."""
    return (
        f"I am your Senior Equity Research Director. {reason} "
        "Please name an ingested company or upload the requested 10-K filing."
    )
