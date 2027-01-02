"""What the saved AI calls add up to, for the admin's Usage tab: per day, person, report type and agent.

One run is one chat message or one upload: all calls with the same turn. It counts on the day of its first call, so every
breakdown adds up to the same total. Costs come from `ai_calls` only (services/ai_usage.py).
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import List, Optional
from zoneinfo import ZoneInfo

from sqlalchemy import DateTime, cast, func
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Query, Session

from app.agents.pipeline.routes import CONVERSATIONAL, all_specs
from app.models import AiCall, User
from app.services.ai_usage import CHAT, TEST, UPLOAD

FULL_REPORT = "full_10k_report"
ROUTE_NAMES = {
    FULL_REPORT: "Full 10-K report",
    "dcf_valuation_only": "DCF valuation",
    "financial_audit_only": "Financial audit",
    "business_moat_only": "Business & moat",
    "risk_factors_only": "Risk factors",
    CONVERSATIONAL: "Question",
}
UPLOAD_NAME = "Upload"
TEST_NAME = "Test run"
STOPPED_EARLY = "Stopped early"  # a chat that ended before its report type was known

AGENT_NAMES = {**{spec.name: spec.label for spec in all_specs()},
               "supervisor": "Supervisor", "report_answerer": "Report Answerer", "ingestion": "Filing upload"}
UNNAMED_AGENT = "Other"
REMOVED_PERSON = "Removed person"


@dataclass(frozen=True)
class Period:
    """The last `days` days on the reader's own clock, today included."""

    today: date
    days: int
    zone: ZoneInfo

    @property
    def dates(self) -> List[date]:
        return [self.today - timedelta(days=back) for back in range(self.days - 1, -1, -1)]

    @property
    def day_starts(self) -> List[datetime]:
        """Worked out here: the database does not know every zone name that browsers send (Asia/Calcutta)."""
        return [datetime.combine(day, time.min, self.zone) for day in self.dates]

    @property
    def end(self) -> datetime:
        return datetime.combine(self.today + timedelta(days=1), time.min, self.zone)


def last_days(days: int, zone: ZoneInfo) -> Period:
    return Period(datetime.now(zone).date(), days, zone)


def _calls(db: Session, period: Period, user_id: Optional[int], *columns) -> Query:
    """Answered calls only: a failed one has no cost, and would count as a call whose cost is unknown."""
    calls = db.query(*columns).filter(AiCall.created_at >= period.day_starts[0], AiCall.created_at < period.end,
                                      AiCall.error.is_(None))
    return calls if user_id is None else calls.filter(AiCall.user_id == user_id)


def _runs(db: Session, period: Period, user_id: Optional[int]):
    """One row per run."""
    return _calls(
        db, period, user_id, AiCall.turn_id, AiCall.user_id,
        func.min(AiCall.created_at).label("at"),
        func.max(AiCall.purpose).label("purpose"),
        func.max(AiCall.route).label("route"),
        func.max(AiCall.ticker).label("ticker"),
        func.coalesce(func.sum(AiCall.cost_usd), 0).label("cost"),
    ).group_by(AiCall.turn_id, AiCall.user_id).subquery()


def _type_name(purpose: str, route: Optional[str]) -> str:
    if purpose == UPLOAD:
        return UPLOAD_NAME
    if purpose == TEST:
        return TEST_NAME
    return ROUTE_NAMES.get(route, route) if route else STOPPED_EARLY


def person_name(user_id: Optional[int], email: Optional[str], username: Optional[str]) -> str:
    return REMOVED_PERSON if user_id is None else email or username


def usage_of(db: Session, period: Period, user_id: Optional[int] = None) -> dict:
    """Totals and breakdowns of the period, of everybody or of one person. `people` always lists everybody."""
    runs = _runs(db, period, user_id)
    count, cost = func.count(), func.sum(runs.c.cost)

    starts = cast(period.day_starts, ARRAY(DateTime(timezone=True)))
    day = func.width_bucket(runs.c.at, starts)
    by_day = {number: (n, spent) for number, n, spent in db.query(day, count, cost).group_by(day)}

    types = db.query(runs.c.purpose, runs.c.route, count, cost).group_by(runs.c.purpose, runs.c.route).order_by(cost.desc()).all()
    spent = sum((row_cost for *_, row_cost in types), Decimal(0))
    full = next(((n, row_cost) for _, route, n, row_cost in types if route == FULL_REPORT), None)

    everyone = _runs(db, period, None)
    everyones_cost = func.sum(everyone.c.cost)
    people = (db.query(everyone.c.user_id, User.email, User.username, func.count(), everyones_cost)
              .outerjoin(User, User.id == everyone.c.user_id)
              .group_by(everyone.c.user_id, User.email, User.username).order_by(everyones_cost.desc()).all())

    agent_cost = func.coalesce(func.sum(AiCall.cost_usd), 0)
    agents = _calls(db, period, user_id, AiCall.agent, agent_cost).group_by(AiCall.agent).order_by(agent_cost.desc())

    return {
        "totals": {
            "spent_usd": float(spent),
            "chats": sum(n for purpose, _, n, _ in types if purpose == CHAT),
            "average_full_report_usd": float(full[1] / full[0]) if full else None,
            "people": db.query(func.count(func.distinct(runs.c.user_id))).scalar(),
        },
        "days": [{"day": date_.isoformat(), "runs": n, "cost_usd": float(day_cost)}
                 for date_, (n, day_cost) in ((d, by_day.get(number, (0, 0))) for number, d in enumerate(period.dates, 1))],
        "people": [{"user_id": id_, "name": person_name(id_, email, username), "runs": n, "cost_usd": float(person_cost)}
                   for id_, email, username, n, person_cost in people],
        "types": [{"name": _type_name(purpose, route), "runs": n, "cost_usd": float(type_cost)}
                  for purpose, route, n, type_cost in types],
        "agents": [{"name": AGENT_NAMES.get(agent, agent or UNNAMED_AGENT), "cost_usd": float(one_cost)}
                   for agent, one_cost in agents],
        "calls_without_cost": _calls(db, period, user_id, func.count()).filter(AiCall.cost_usd.is_(None)).scalar(),
    }


def latest_runs(db: Session, period: Period, user_id: Optional[int], limit: int) -> dict:
    """The newest runs of the period, and how many there are in all."""
    runs = _runs(db, period, user_id)
    rows = (db.query(runs, User.email, User.username).outerjoin(User, User.id == runs.c.user_id)
            .order_by(runs.c.at.desc(), runs.c.turn_id).limit(limit))
    return {
        "total": db.query(func.count()).select_from(runs).scalar(),
        "runs": [{"id": row.turn_id, "at": row.at.isoformat(), "person": person_name(row.user_id, row.email, row.username),
                  "type": _type_name(row.purpose, row.route), "ticker": row.ticker, "cost_usd": float(row.cost)}
                 for row in rows],
    }
