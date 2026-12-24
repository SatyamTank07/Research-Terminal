"""The session record every turn writes back; the one place that decides which keys persist."""

from dataclasses import asdict
from typing import Any, Dict, Mapping, Optional

from app.agents.specialized.supervisor.modules.session_continuity.schema import PendingInput, SessionFiling
from app.agents.specialized.supervisor.modules.valuation_parameters import SESSION_KEY

PENDING_REPORT = "pending_report_type"  # asked for before a company was named; lives for one turn
PENDING_INPUT = "pending_input"  # a valuation waiting for the number we asked for; lives for one turn


def remember_turn(
    session: Dict[str, Any],
    overrides: Dict[str, Any],
    filing: Optional[SessionFiling] = None,
    query_type: Optional[str] = None,
    pending_report: Optional[str] = None,
    pending_input: Optional[PendingInput] = None,
) -> Dict[str, Any]:
    """A research turn starts a fresh record for its filing and report type; a chat turn keeps the active record.

    Both remember the valuation overrides (or forget them when there are none left). `pending_report` is the report a
    message asked for without naming a company; the next turn uses it or drops it, and so
    it does with `pending_input`.
    """
    if filing is None:
        remembered = dict(session)
    else:
        remembered = {
            "active_ticker": filing.ticker,
            "active_company": filing.company_name,
            "active_fiscal_year": filing.fiscal_year,
            "available_fiscal_years": filing.available_fiscal_years,
            "last_query_type": query_type,
        }
    if overrides:
        remembered[SESSION_KEY] = overrides
    else:
        remembered.pop(SESSION_KEY, None)
    remembered.pop(PENDING_REPORT, None)
    if pending_report:
        remembered[PENDING_REPORT] = pending_report
    remembered.pop(PENDING_INPUT, None)
    if pending_input:
        remembered[PENDING_INPUT] = {**asdict(pending_input), "inputs": list(pending_input.inputs)}  # as JSON gives it back
    return remembered


def pending_input_of(session: Mapping[str, Any]) -> Optional[PendingInput]:
    stored = session.get(PENDING_INPUT)
    return PendingInput(**{**stored, "inputs": tuple(stored["inputs"])}) if stored else None
