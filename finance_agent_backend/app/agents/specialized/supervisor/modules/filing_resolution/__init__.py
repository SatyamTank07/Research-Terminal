"""Which 10-K: the year typed or said in words, else the session's year on a follow-up, else the latest; substitution flagged."""

from app.agents.specialized.supervisor.modules.filing_resolution.calculate import (
    choose_filing_year,
    explain_missing_filing,
    may_ask_for_a_year,
    resolve_requested_year,
    typed_filing_year,
    year_meant,
    years_typed,
)
from app.agents.specialized.supervisor.modules.filing_resolution.schema import (
    FilingChoice,
    RequestedYear,
    YearReference,
)

__all__ = [
    "FilingChoice",
    "RequestedYear",
    "YearReference",
    "choose_filing_year",
    "explain_missing_filing",
    "may_ask_for_a_year",
    "resolve_requested_year",
    "typed_filing_year",
    "year_meant",
    "years_typed",
]
