"""What the admin sees of the recorded runs (run_activity.py) and the saved log (app_log.py)."""

from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Query, Session

from app.agents.pipeline.routes import all_specs
from app.models import ActivityRun, ActivityStep, ActivityStepData, AiCall, AiCallText, AppLog, ChatMessage, User
from app.services.ai_usage import UPLOAD
from app.services.run_activity import FAILED, FINISHED, INTERRUPTED, RUNNING, SKIPPED
from app.services.usage_report import AGENT_NAMES, ROUTE_NAMES, UPLOAD_NAME, person_name

# The agent that each output comes from
AUTHORS = {spec.output_key: spec.label for spec in all_specs()}

CHAT_NAME = "Chat"  # until the Supervisor has chosen the report type

# Which runs a list shows; the third choice is RUNNING
ALL, PROBLEMS = "all", "problems"


def _seconds(started: datetime, finished: Optional[datetime], status: str) -> Optional[float]:
    """How long it took, or has taken so far; None when a restart cut it off, because nobody saw its end."""
    end = finished or (datetime.now(timezone.utc) if status == RUNNING else None)
    return None if end is None else round((end - started).total_seconds(), 1)


def _agent_name(agent: Optional[str]) -> Optional[str]:
    return AGENT_NAMES.get(agent, agent) if agent else None


def _about(run: ActivityRun) -> dict:
    """What the run was for."""
    return {"id": run.turn_id, "ticker": run.ticker, "file_name": run.file_name,
            "type": UPLOAD_NAME if run.purpose == UPLOAD else ROUTE_NAMES.get(run.route, run.route) or CHAT_NAME}


def _runs(db: Session, show: str = ALL, user_id: Optional[int] = None) -> Query:
    """Each run with its person, its cost, and what its steps add up to. `PROBLEMS` are the runs that failed or were cut
    off, and the finished ones with a warning or without an agent's part."""
    steps = (db.query(ActivityStep.turn_id, func.sum(ActivityStep.warnings).label("warnings"),
                      func.count().filter(ActivityStep.status.in_((FAILED, SKIPPED))).label("missing"),
                      func.array_agg(ActivityStep.agent).filter(ActivityStep.status == RUNNING).label("working"))
             .group_by(ActivityStep.turn_id).subquery())
    costs = db.query(AiCall.turn_id, func.sum(AiCall.cost_usd).label("cost")).group_by(AiCall.turn_id).subquery()
    warnings = ActivityRun.warnings + func.coalesce(steps.c.warnings, 0)
    missing = func.coalesce(steps.c.missing, 0)
    runs = (db.query(ActivityRun, User.email, User.username, warnings.label("warnings"), missing.label("missing"),
                     steps.c.working, func.coalesce(costs.c.cost, 0).label("cost"))
            .join(User, User.id == ActivityRun.user_id)
            .outerjoin(steps, steps.c.turn_id == ActivityRun.turn_id)
            .outerjoin(costs, costs.c.turn_id == ActivityRun.turn_id))
    if user_id is not None:
        runs = runs.filter(ActivityRun.user_id == user_id)
    if show == RUNNING:
        runs = runs.filter(ActivityRun.status == RUNNING)
    elif show == PROBLEMS:
        runs = runs.filter(or_(ActivityRun.status.in_((FAILED, INTERRUPTED)),
                               and_(ActivityRun.status == FINISHED, or_(warnings > 0, missing > 0))))
    return runs


def _run_row(row) -> dict:
    run: ActivityRun = row.ActivityRun
    return {
        **_about(run), "started_at": run.started_at.isoformat(),
        "seconds": _seconds(run.started_at, run.finished_at, run.status),
        "person": person_name(run.user_id, row.email, row.username),
        "status": run.status, "message": run.message,
        "warnings": row.warnings,
        "missing_agents": row.missing,  # failed or skipped: the report lacks their part
        "working": [_agent_name(agent) for agent in row.working or []] if run.status == RUNNING else [],
        "cost_usd": float(row.cost),
    }


def list_runs(db: Session, show: str, user_id: Optional[int], limit: int) -> dict:
    """The newest runs, and how many there are in all and right now."""
    runs = _runs(db, show, user_id)
    newest = runs.order_by(ActivityRun.started_at.desc(), ActivityRun.turn_id).limit(limit)
    return {"total": runs.count(), "running": _runs(db, RUNNING, user_id).count(), "runs": [_run_row(row) for row in newest]}


def _answer(db: Session, question: Optional[ChatMessage]) -> Optional[str]:
    """What the chat answered: the message right after the question, unless it only says that the run failed."""
    if question is None:
        return None
    following = (db.query(ChatMessage).filter(ChatMessage.conversation_id == question.conversation_id,
                                              ChatMessage.created_at > question.created_at)
                 .order_by(ChatMessage.created_at).first())
    return following.content if following and following.role == "assistant" and not following.is_error else None


def read_run(db: Session, turn_id: str) -> Optional[dict]:
    """One run with its question, answer, agents, AI calls and saved log lines."""
    row = _runs(db).filter(ActivityRun.turn_id == turn_id).first()
    if row is None:
        return None
    run: ActivityRun = row.ActivityRun
    question = db.get(ChatMessage, run.message_id) if run.message_id else None
    steps = db.query(ActivityStep).filter(ActivityStep.turn_id == turn_id).order_by(ActivityStep.started_at, ActivityStep.id)
    calls = db.query(AiCall).filter(AiCall.turn_id == turn_id).order_by(AiCall.created_at, AiCall.id)
    lines = db.query(AppLog).filter(AppLog.turn_id == turn_id).order_by(AppLog.at, AppLog.id)
    return {
        **_run_row(row),
        "question": question.content if question else None,  # None for an upload, and once the chat is deleted
        "answer": _answer(db, question),
        "steps": [{"id": step.id, "agent": _agent_name(step.agent), "status": step.status, "message": step.message,
                   "warnings": step.warnings,
                   "after_seconds": round((step.started_at - run.started_at).total_seconds(), 1),
                   "seconds": _seconds(step.started_at, step.finished_at, step.status)} for step in steps],
        "calls": [{"id": call.id, "at": call.created_at.isoformat(), "agent": _agent_name(call.agent), "model": call.model,
                   "input_tokens": call.input_tokens, "output_tokens": call.output_tokens,
                   "cost_usd": None if call.cost_usd is None else float(call.cost_usd),
                   "seconds": None if call.duration_ms is None else round(call.duration_ms / 1000, 1),
                   "error": call.error} for call in calls],
        "logs": _log_rows(db, lines.all()),
    }


def read_step(db: Session, step_id: int) -> Optional[dict]:
    """What one agent received and passed on; None when it is not kept (any more)."""
    data = db.get(ActivityStepData, step_id)
    return data and {"about": data.received["about"],
                     "agents": [AUTHORS.get(key, key) for key in data.received["outputs"]], "result": data.result}


def read_call(db: Session, call_id: str) -> Optional[dict]:
    """The prompt and the reply of one AI call; None when they are not kept (any more)."""
    texts = db.get(AiCallText, call_id)
    return texts and {"prompt": texts.prompt, "reply": texts.reply}


def _log_rows(db: Session, lines: List[AppLog]) -> List[dict]:
    ids = {line.user_id for line in lines if line.user_id is not None}
    people: Dict[int, str] = {id_: person_name(id_, email, username) for id_, email, username in
                              db.query(User.id, User.email, User.username).filter(User.id.in_(ids))}
    turns = {line.turn_id for line in lines if line.turn_id is not None}
    runs = {run.turn_id: _about(run) for run in db.query(ActivityRun).filter(ActivityRun.turn_id.in_(turns))}
    return [{"id": line.id, "at": line.at.isoformat(), "level": line.level, "logger": line.logger,
             "message": line.message, "trace": line.trace, "person": people.get(line.user_id),
             "agent": _agent_name(line.agent), "run": runs.get(line.turn_id)} for line in lines]


def list_logs(db: Session, level: Optional[str], agent: Optional[str], user_id: Optional[int], text: Optional[str],
              limit: int) -> dict:
    """The newest saved log lines. `text` is looked for in the message and the error trace."""
    lines = db.query(AppLog)
    if level:
        lines = lines.filter(AppLog.level.in_(("ERROR", "CRITICAL") if level == "ERROR" else (level,)))
    if agent:
        lines = lines.filter(AppLog.agent == agent)
    if user_id is not None:
        lines = lines.filter(AppLog.user_id == user_id)
    if text:
        lines = lines.filter(or_(AppLog.message.icontains(text, autoescape=True), AppLog.trace.icontains(text, autoescape=True)))
    newest = lines.order_by(AppLog.at.desc(), AppLog.id.desc()).limit(limit)
    return {"total": lines.count(), "logs": _log_rows(db, newest.all()),
            "agents": [{"id": id_, "name": name} for id_, name in AGENT_NAMES.items()]}
