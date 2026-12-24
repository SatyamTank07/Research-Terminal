"""The made-up desk every routing case is played on: the 10-Ks we hold, the saved reports, the chats and the date.

Data only, so a case can be written from this file without knowing how the router works. The companies are real and
the years are fixed here, so ingesting a filing or a new calendar year never changes an expected answer.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Mapping, Tuple

TODAY = date(2026, 12, 24)

# Ticker -> (company name, fiscal years with a 10-K, newest first). Any other company is not held.
CATALOG: Mapping[str, Tuple[str, Tuple[int, ...]]] = {
    "AAPL": ("Apple Inc.", (2026, 2025, 2024)),
    "AMZN": ("AMAZON.COM, INC.", (2025, 2024, 2023, 2022, 2021)),
    "COST": ("Costco Wholesale Corp", (2026,)),
    "F": ("Ford Motor Co", (2025, 2024)),
    "GOOGL": ("Alphabet Inc.", (2025, 2024)),
    "JNJ": ("Johnson & Johnson", (2025, 2024, 2023)),
    "KO": ("Coca-Cola Co", (2025, 2023)),  # 2024 is missing on purpose
    "MCD": ("McDonald's Corp", (2025,)),
    "META": ("Meta Platforms, Inc.", (2025,)),
    "MSFT": ("Microsoft Corp", (2026, 2025, 2024)),
    "NVDA": ("NVIDIA CORP", (2026, 2025, 2024)),
    "PFE": ("Pfizer Inc.", (2025, 2024, 2023)),
    "TSLA": ("Tesla, Inc.", (2025, 2024, 2023)),
    "V": ("Visa Inc.", (2026, 2025)),
    "WMT": ("Walmart Inc.", (2026, 2025, 2024)),
}

# Full reports the user already has (the golden runs): ticker -> the fiscal year the report is on. A report also holds
# the years before it that its 10-K prints. Apple's is on FY2025 although a FY2026 10-K is held.
SAVED_REPORTS: Mapping[str, int] = {"AAPL": 2025, "AMZN": 2025, "NVDA": 2026, "TSLA": 2025}


@dataclass(frozen=True)
class Chat:
    """What the chat holds before the graded message: what the app remembers, and the messages on screen."""

    session: Dict[str, Any] = field(default_factory=dict)
    earlier: Tuple[str, ...] = ()  # alternating user / assistant


def _after_report(ticker: str, asked: str, report: str = "full_10k_report", **inputs: float) -> Chat:
    name, years = CATALOG[ticker]
    year = SAVED_REPORTS[ticker]
    session: Dict[str, Any] = {
        "active_ticker": ticker, "active_company": name, "active_fiscal_year": year,
        "available_fiscal_years": list(years), "last_query_type": report,
    }
    if inputs:
        session["valuation_overrides"] = {"ticker": ticker, **inputs}
    return Chat(session, (asked, f"# {name} ({ticker}): FY{year} report\n\nThe report is ready."))


def _asked_which_wacc(before: Chat) -> Chat:
    waiting = {"inputs": ["wacc"], "report": "dcf_valuation_only", "ticker": before.session["active_ticker"],
               "year": before.session["active_fiscal_year"]}
    question = "What WACC should I use? Please give a number (between 3% and 25%). I have not run anything yet."
    return Chat({**before.session, "pending_input": waiting}, (*before.earlier, "Use a higher WACC", question))


CHATS: Mapping[str, Chat] = {
    "new": Chat(),
    "apple": _after_report("AAPL", "Analyze Apple for fiscal 2025"),
    "apple_9pct_wacc": _after_report(
        "AAPL", "Value Apple for fiscal 2025 with a 9% WACC", "dcf_valuation_only", wacc=0.09),
    "apple_9pct_wacc_beta_1.4": _after_report(
        "AAPL", "Value Apple for fiscal 2025 with a 9% WACC and a beta of 1.4", "dcf_valuation_only", wacc=0.09, beta=1.4),
    # The user wanted a higher WACC and we asked which.
    "apple_asked_which_wacc": _asked_which_wacc(_after_report("AAPL", "Analyze Apple for fiscal 2025")),
    "nvidia": _after_report("NVDA", "Analyze Nvidia"),
    "tesla": _after_report("TSLA", "Analyze Tesla"),
    # The user asked for a valuation at 8% and has not said of which company.
    "dcf_8pct_no_company": Chat(
        {"valuation_overrides": {"ticker": None, "wacc": 0.08}, "pending_report_type": "dcf_valuation_only"},
        ("Run a DCF with an 8% discount rate", "Which company or stock ticker would you like me to evaluate?"),
    ),
    "general": Chat(earlier=("What is free cash flow?", "The cash left after capital spending.")),
}
