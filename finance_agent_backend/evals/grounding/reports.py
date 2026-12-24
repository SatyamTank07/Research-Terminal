"""A finished report as the grounding evals read it, kept on disk so scoring it again is free."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.agents.pipeline.grounding import RunGrounding
from app.agents.pipeline.run_state import FinishedRun
from app.services.research_run_store import dump_outputs, load_outputs

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "grounding"
REPORTS_DIR = CACHE_DIR / "reports"


@dataclass(frozen=True)
class StoredReport:
    ticker: str
    company_name: str
    fiscal_year: int
    outputs: Dict[str, Any]  # the agents' own objects, by output key
    prose_slots: Dict[str, str]
    notes: Tuple[str, ...]
    grounding: RunGrounding


def save_report(run: FinishedRun, folder: Path = REPORTS_DIR) -> StoredReport:
    folder.mkdir(parents=True, exist_ok=True)
    context = run.context
    (folder / f"{context.ticker}.json").write_text(json.dumps({
        "ticker": context.ticker, "company_name": context.company_name, "fiscal_year": context.fiscal_year,
        "outputs": dump_outputs(run.outputs), "prose_slots": run.prose_slots, "notes": list(run.notes),
        "grounding": run.grounding.model_dump(),
    }), encoding="utf-8")
    return load_report(context.ticker, folder)


def load_report(ticker: str, folder: Path = REPORTS_DIR) -> Optional[StoredReport]:
    path = folder / f"{ticker}.json"
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    return StoredReport(
        ticker=stored["ticker"], company_name=stored["company_name"], fiscal_year=stored["fiscal_year"],
        outputs=load_outputs(stored["outputs"]), prose_slots=stored["prose_slots"], notes=tuple(stored["notes"]),
        grounding=RunGrounding.model_validate(stored["grounding"]),
    )
