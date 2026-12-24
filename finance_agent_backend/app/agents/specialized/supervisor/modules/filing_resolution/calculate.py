"""Fiscal-year anchor precedence: the year typed, the year said in words, session year on a follow-up, latest year."""

import logging
import re
from datetime import date
from typing import Any, Dict, List, Optional, Sequence

from app.agents.specialized.supervisor.modules.company_resolution import names_entity
from app.agents.specialized.supervisor.modules.filing_resolution.schema import (
    FilingChoice,
    RequestedYear,
    YearReference,
)

logger = logging.getLogger("finance_agent.agents.supervisor")

_FISCAL_YEAR = re.compile(r"\b(?:fy|fiscal(?:\s+year)?)\s*['’]?(\d{4}|\d{2})\b", re.IGNORECASE)
_BARE_YEAR = re.compile(r"(?<![$€£\d.,])\b((?:19|20)\d{2})\b(?![.,]\d|\s*(?:%|dollars?\b|usd\b))", re.IGNORECASE)  # not "$2000"
_SHORT_YEAR = re.compile(r"(?<!\w)['’](\d{2})\b")  # "the '23 10-K"
_ONES = {word: n for n, word in enumerate("one two three four five six seven eight nine".split(), 1)}
_TEENS = {word: n for n, word in enumerate(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 10)}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_SPELLED_YEAR = re.compile(  # "twenty twenty-four", "two thousand and nine"; "twenty one" is a number, not a year
    rf"\b(?:twenty[\s-]+|two\s+thousand\s+(?:and\s+)?(?:(?P<low>{'|'.join(_ONES)})\b)?)"
    rf"(?(low)|(?:(?P<teen>{'|'.join(_TEENS)})|(?P<ten>{'|'.join(_TENS)})(?:[\s-](?P<one>{'|'.join(_ONES)}))?)\b)", re.IGNORECASE)

_YEAR_WORDS = re.compile(
    r"\b(?:year|last|latest|newest|newer|recent|current|previous|prior|preceding|before|earlier|earliest|first|older|oldest|ago)\b",
    re.IGNORECASE)


class YearNotInMessage(ValueError):
    """The model returned a typed year that the user did not type."""


def _bare_years(text: str) -> List[int]:
    spelled = []
    for match in _SPELLED_YEAR.finditer(text):
        word = {name: (value or "").lower() for name, value in match.groupdict().items()}
        spelled.append(2000 + _ONES.get(word["low"], 0) + _TEENS.get(word["teen"], 0) + _TENS.get(word["ten"], 0)
                       + _ONES.get(word["one"], 0))
    return [int(raw) for raw in _BARE_YEAR.findall(text)] + [2000 + int(raw) for raw in _SHORT_YEAR.findall(text)] + spelled


def _fiscal_years(text: str) -> List[int]:
    return [int(raw) if len(raw) == 4 else 2000 + int(raw) for raw in _FISCAL_YEAR.findall(text)]


def years_typed(text: str) -> List[int]:
    """The filing years the user typed: 'FY2023' / 'fiscal 2023' / "FY'23" first, then '2023' / "'23" / 'twenty
    twenty-three'.

    A later year is how far to forecast ("out to 2031"), not a filing. Next year counts only as a fiscal year, because
    some companies close fiscal 2027 in January 2027.
    """
    text, this_year = text or "", date.today().year
    found = [year for year in _fiscal_years(text) if year <= this_year + 1]
    found += [year for year in _bare_years(text) if year <= this_year]
    return list(dict.fromkeys(found))


def typed_filing_year(text: str, judged: Optional[int] = None) -> Optional[int]:
    """The one filing year of the message: the judge's pick when the user typed it, else the first one typed."""
    years = years_typed(text)
    return judged if judged in years else next(iter(years), None)


def may_ask_for_a_year(text: str, judged: Optional[int] = None, in_use: Optional[int] = None) -> bool:
    """True when the message types a year or has a word that can point to one, or when the judge saw one that is not
    simply the chat's: worth a call that reads it."""
    return judged not in (None, in_use) or bool(years_typed(text)) or bool(_YEAR_WORDS.search(text or ""))


def year_meant(
    reference: YearReference, message: str, available_years: Sequence[int], in_use: Optional[int],
) -> Optional[int]:
    """The fiscal year the message asks for; None when it asks for none. Raises when the model made a year up.
    `message`: the text the model read, so a year of the message before counts for "the same year".

    "Last year" is the newest 10-K, whatever month the company closes its year in, so one year back from today is too."""
    newest, back = available_years[0], reference.years_back
    if reference.used_for != "which_report" or reference.counted_from == "none":
        return None
    # "The one before the 2025 filing" may come back as one before the newest, with 2025 beside it: the year is surer.
    beside = reference.counted_from == "newest" and years_typed(reference.typed or "")
    if reference.counted_from == "typed" or (beside and beside[0] in years_typed(message)):
        year = _confirmed_year(reference.typed or "", message)
        return None if year is None else year - back
    if reference.counted_from == "today":
        return newest if back <= 1 else min(newest, date.today().year - back)
    if reference.counted_from == "oldest":
        return available_years[-1] - back
    return (in_use if reference.counted_from == "in_use" and in_use else newest) - back


def _confirmed_year(typed: str, message: str) -> Optional[int]:
    """The year the model copied, when it stands in the message; None when it only says how far to forecast."""
    named = [*_fiscal_years(typed), *_bare_years(typed)]
    written = {*_fiscal_years(message), *_bare_years(message)}
    if not named and re.fullmatch(r"\d{2}", typed.strip()) and re.search(rf"\b{typed.strip()}\b", message):
        named = [2000 + int(typed)]  # "the 23 10-K"
        written.update(named)
    if not named or named[0] not in written:
        raise YearNotInMessage(typed)
    ahead = named[0] > date.today().year and named[0] not in years_typed(message)
    return None if ahead else named[0]


def resolve_requested_year(
    year: Optional[int], user_query: str, ticker: str, session: Dict[str, Any], newest: int, misread: bool = False,
) -> RequestedYear:
    """`year`: the one the user asked for, if any. Without it, a follow-up about the active company that does not name
    the company keeps the session's fiscal year instead of jumping to the latest filing. `misread`: the message may
    have asked for a year and we could not read it, so the user is told which one is used."""
    told = "Used the FY{} filing: I could not tell which year you meant."
    if year:
        return RequestedYear(year, told.format(year) if misread else None)
    session_ticker = (session.get("active_ticker") or "").upper() or None
    if (
        ticker.upper() == session_ticker
        and session.get("active_fiscal_year")
        and not names_entity(user_query, session_ticker, session.get("active_company"))
    ):
        year = int(session["active_fiscal_year"])
    if misread:
        return RequestedYear(year, told.format(year or newest))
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
