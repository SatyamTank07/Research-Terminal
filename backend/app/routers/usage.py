"""What the AI calls of the app cost, for the admin's Usage tab. Only the admin may call these routes."""

from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.routers.admin import require_admin
from app.services import usage_report

router = APIRouter(prefix="/admin/usage", tags=["Admin"], dependencies=[Depends(require_admin)])


def usage_period(days: int = Query(30, ge=1, le=366), time_zone: str = Query("UTC", max_length=64)) -> usage_report.Period:
    """The last `days` days, cut at midnight in the reader's time zone."""
    try:
        return usage_report.last_days(days, ZoneInfo(time_zone))
    except (KeyError, ValueError, OSError):  # ZoneInfo raises each of them for a name it cannot use
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unknown time zone.")


@router.get("")
def read_usage(period: usage_report.Period = Depends(usage_period), user_id: Optional[int] = None,
               db: Session = Depends(get_db)):
    """What was spent in the period: totals, and per day, person, report type and agent."""
    return usage_report.usage_of(db, period, user_id)


@router.get("/runs")
def list_runs(period: usage_report.Period = Depends(usage_period), user_id: Optional[int] = None,
              limit: int = Query(20, ge=1), db: Session = Depends(get_db)):
    """The newest chats and uploads of the period with their cost; never what was written in them."""
    return usage_report.latest_runs(db, period, user_id, limit)
