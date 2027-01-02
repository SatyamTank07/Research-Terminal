"""What the app is doing and what went wrong, for the admin's Activity and Logs tabs. Only the admin may call these routes."""

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.routers.admin import require_admin
from app.services import activity_report

router = APIRouter(prefix="/admin", tags=["Admin"], dependencies=[Depends(require_admin)])

LIMIT = Query(20, ge=1, le=500)


@router.get("/activity")
def list_runs(show: Literal["all", "running", "problems"] = "all", user_id: Optional[int] = None, limit: int = LIMIT,
              db: Session = Depends(get_db)):
    """The newest chats and uploads, running ones included; never what was written in them."""
    return activity_report.list_runs(db, show, user_id, limit)


@router.get("/activity/{run_id}")
def read_run(run_id: str, db: Session = Depends(get_db)):
    """One run: its question, answer, agents, AI calls and log lines."""
    run = activity_report.read_run(db, run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    return run


@router.get("/activity/steps/{step_id}")
def read_step(step_id: int, db: Session = Depends(get_db)):
    """What one agent received and passed on, or null when it is not kept."""
    return activity_report.read_step(db, step_id)


@router.get("/activity/calls/{call_id}")
def read_call(call_id: str, db: Session = Depends(get_db)):
    """The prompt and the reply of one AI call, or null when they are not kept."""
    return activity_report.read_call(db, call_id)


@router.get("/logs")
def list_logs(level: Optional[Literal["WARNING", "ERROR"]] = None, agent: Optional[str] = None,
              user_id: Optional[int] = None, text: Optional[str] = Query(None, max_length=200), limit: int = LIMIT,
              db: Session = Depends(get_db)):
    """The newest warnings and errors of the last 30 days."""
    return activity_report.list_logs(db, level, agent, user_id, text, limit)
