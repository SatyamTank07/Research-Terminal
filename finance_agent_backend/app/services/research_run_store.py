"""Saved research runs: every finished run's agent outputs, so a later question can be answered from them.

A chat message keeps only the report text. A saved run keeps the outputs the report was built from, and loading it
gives back the agents' own objects, so its facts and their citations are rebuilt by the same code that built the
report. Saving never raises (the reply matters more than the record), and a run that no longer fits today's schemas
loads as None, the same as no saved run.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, ValidationError

from app.agents.pipeline.grounding import RunGrounding
from app.agents.pipeline.run_state import FinishedRun
from app.agents.specialized.business_strategist import BusinessMoatOutput
from app.agents.specialized.financial_auditor import FinancialAuditOutput
from app.agents.specialized.forecasting_analyst import ForecastOutput
from app.agents.specialized.risk_analyst import RiskAuditOutput
from app.agents.specialized.valuation_specialist import DCFValuationOutput
from app.database import SessionLocal
from app.models import ResearchRun

logger = logging.getLogger("finance_agent.services.research_runs")

# Run-state output key -> the schema it is loaded back into.
OUTPUT_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "business_moat": BusinessMoatOutput,
    "financial_audit": FinancialAuditOutput,
    "risk_audit": RiskAuditOutput,
    "forecast": ForecastOutput,
    "dcf_valuation": DCFValuationOutput,
}


@dataclass(frozen=True)
class SavedRunInfo:
    """What a saved run is about, without its (large) outputs."""

    id: str
    conversation_id: str
    ticker: str
    company_name: str
    fiscal_year: int
    route: str
    output_keys: Tuple[str, ...]  # the outputs the run produced
    created_at: datetime
    valuation_overrides: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SavedRun:
    """A saved run with its outputs as the agents' own objects."""

    info: SavedRunInfo
    outputs: Dict[str, BaseModel]
    prose_slots: Dict[str, str]  # the report's model-written prose, in fact-slot form
    notes: Tuple[str, ...]
    grounding: Optional[RunGrounding] = None  # None for a run saved before the counts were kept


def dump_outputs(outputs: Dict[str, Any]) -> Dict[str, Any]:
    """The outputs as plain JSON; an agent that was skipped or failed left None and is not stored."""
    return {
        key: json.loads(outputs[key].model_dump_json())
        for key in OUTPUT_SCHEMAS
        if outputs.get(key) is not None
    }


def load_outputs(stored: Dict[str, Any]) -> Dict[str, BaseModel]:
    """The stored JSON as the agents' objects; raises when one no longer fits its schema."""
    return {key: OUTPUT_SCHEMAS[key].model_validate(value) for key, value in stored.items() if key in OUTPUT_SCHEMAS}


def save_run(run: FinishedRun, user_id: int, conversation_id: str, message_id: str) -> Optional[str]:
    """Stores a finished run beside the assistant message that shows its report; the run id, or None on failure."""
    context = run.context
    db = SessionLocal()  # its own session: a failure here cannot touch the chat turn's
    try:
        outputs = dump_outputs(run.outputs)
        row = ResearchRun(
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            ticker=context.ticker,
            company_name=context.company_name,
            fiscal_year=context.fiscal_year,
            route=context.route,
            valuation_overrides=dict(context.valuation_overrides),
            output_keys=list(outputs),
            outputs=outputs,
            prose_slots=dict(run.prose_slots),
            notes=list(run.notes),
            grounding=run.grounding.model_dump(),
        )
        db.add(row)
        db.commit()
        return row.id
    except Exception:
        db.rollback()
        logger.exception(f"Research run for {context.ticker} FY{context.fiscal_year} was not saved; the reply is unaffected.")
        return None
    finally:
        db.close()


_INFO_COLUMNS = (
    ResearchRun.id, ResearchRun.conversation_id, ResearchRun.ticker, ResearchRun.company_name, ResearchRun.fiscal_year,
    ResearchRun.route, ResearchRun.output_keys, ResearchRun.created_at, ResearchRun.valuation_overrides,
)


def _info(row: Any) -> SavedRunInfo:
    return SavedRunInfo(
        id=row.id, conversation_id=row.conversation_id, ticker=row.ticker, company_name=row.company_name,
        fiscal_year=row.fiscal_year, route=row.route, output_keys=tuple(row.output_keys or ()),
        created_at=row.created_at, valuation_overrides=dict(row.valuation_overrides or {}),
    )


def find_runs(user_id: int, ticker: str) -> List[SavedRunInfo]:
    """The user's saved runs for a ticker, newest first, without their outputs."""
    db = SessionLocal()
    try:
        rows = (
            db.query(*_INFO_COLUMNS)
            .filter(ResearchRun.user_id == user_id, ResearchRun.ticker == ticker.strip().upper())
            .order_by(ResearchRun.created_at.desc())
            .all()
        )
        return [_info(row) for row in rows]
    finally:
        db.close()


def load_run(run_id: str) -> Optional[SavedRun]:
    """A saved run with its outputs; None when it does not exist or was saved under a schema that has changed since."""
    db = SessionLocal()
    try:
        row = db.get(ResearchRun, run_id)
        if row is None:
            return None
        try:
            outputs = load_outputs(row.outputs or {})
            grounding = RunGrounding.model_validate(row.grounding) if row.grounding else None
        except ValidationError as e:
            logger.warning(f"Saved run {run_id} no longer fits the agents' schemas and is ignored: {e}")
            return None
        return SavedRun(info=_info(row), outputs=outputs, prose_slots=dict(row.prose_slots or {}),
                        notes=tuple(row.notes or ()), grounding=grounding)
    finally:
        db.close()
