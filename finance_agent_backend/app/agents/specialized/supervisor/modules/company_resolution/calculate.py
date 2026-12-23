"""Ticker precedence for a research turn; no ticker anywhere means the desk asks which company."""

import logging
import re
from typing import Any, Mapping, Optional

from app.agents.specialized.supervisor.modules.company_resolution.schema import ResolvedCompany

logger = logging.getLogger("finance_agent.agents.supervisor")

CLARIFY_ENTITY_MESSAGE = (
    "I am your Senior Equity Research Director. Which company or stock ticker would you like me to evaluate?"
)


_COMPANY_STOPWORDS = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "holdings", "group", "the", "com"}


def names_entity(text: str, ticker: Optional[str], company_name: Optional[str]) -> bool:
    """True when the message names the company (ticker or first distinctive word of its name)."""
    words = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return bool(ticker and ticker.lower() in words) or _names_by_name(words, company_name)


def _names_by_name(words: set, company_name: Optional[str]) -> bool:
    name_words = [w for w in re.findall(r"[a-z0-9]+", (company_name or "").lower()) if w not in _COMPANY_STOPWORDS]
    return bool(name_words) and name_words[0] in words


def message_names_company(text: str, extracted_ticker: Optional[str], session: Mapping[str, Any]) -> bool:
    """True when the judge's ticker comes from this message, not only from the active session.

    The active ticker counts only in capitals and with two letters or more: "what is a DCF?" does not name the
    company with the ticker A.
    """
    if not extracted_ticker:
        return False
    if extracted_ticker.upper() != (session.get("active_ticker") or "").upper():
        return True
    words = set(re.findall(r"[A-Za-z0-9]+", text or ""))
    if len(extracted_ticker) > 1 and extracted_ticker.upper() in words:
        return True
    return _names_by_name({word.lower() for word in words}, session.get("active_company"))


def resolve_company(
    explicit_ticker: Optional[str], extracted_ticker: Optional[str], session_ticker: Optional[str]
) -> Optional[ResolvedCompany]:
    """Explicit argument, then the judge's extraction, then the active session ticker; None when all are empty."""
    if explicit_ticker:
        return ResolvedCompany(ticker=explicit_ticker, source="explicit")
    if extracted_ticker:
        return ResolvedCompany(ticker=extracted_ticker, source="extracted")
    if session_ticker:
        logger.info(f"Supervisor: no ticker extracted; continuing with the active session ticker {session_ticker}.")
        return ResolvedCompany(ticker=session_ticker, source="session")
    return None
