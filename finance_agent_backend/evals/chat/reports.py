"""The saved reports the questions are asked about: four golden runs (offline, free) and two companies nobody tuned on.

The unseen two are drawn with a fixed seed from the ingested companies, without the golden four, the sealed holdout and
any company whose filing shaped this code. Each needs one paid full report, kept on disk afterwards.
"""

import asyncio
import json
import random
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set
from unittest.mock import patch

from app.agents import MultiAgentOrchestrator
from app.agents.specialized.report_answerer import ReportRecord
from app.agents.specialized.supervisor import SupervisorAgent, SupervisorExtraction
from app.services.research_run_store import OUTPUT_SCHEMAS, dump_outputs, load_outputs
from evals.chat.calls import CACHE_DIR, saved_text

SEED = 20261223
UNSEEN = 2
GOLDEN_RUNS = ("full_aapl_2025", "full_amzn_2025", "full_nvda_2026", "full_tsla_2025")
GOLDEN_TICKERS = {"AAPL", "AMZN", "NVDA", "TSLA"}
SHAPED_THE_CODE = {"WSM"}  # its fiscal-year labels led to the year guard on segment facts, so it is not unseen
SNAPSHOTS = Path(__file__).resolve().parents[2] / "tests" / "golden" / "snapshots"
RUNS_DIR = CACHE_DIR / "reports"


def golden_reports() -> List[ReportRecord]:
    reports = []
    for name in GOLDEN_RUNS:
        outputs = json.loads((SNAPSHOTS / f"{name}.json").read_text(encoding="utf-8"))["outputs"]
        report = outputs["final_report"]
        reports.append(ReportRecord(
            ticker=report["ticker"], company_name=report["company_name"], fiscal_year=report["fiscal_year"],
            report_date=date(2026, 10, 28), prose_slots=report["prose_slots"], notes=tuple(outputs["pipeline_notes"]),
            outputs=load_outputs({key: outputs[key] for key in OUTPUT_SCHEMAS if outputs.get(key)}),
        ))
    return reports


def draw_unseen(ingested: Iterable[str], excluded: Set[str], seed: int = SEED, count: int = UNSEEN) -> List[str]:
    """The same seed and the same ingested companies always give the same draw."""
    pool = sorted(set(ingested) - excluded)
    random.Random(seed).shuffle(pool)
    return pool[:count]


def unseen_tickers() -> List[str]:
    from app.database import SessionLocal
    from app.models import ANNUAL_REPORT_FILING_TYPE, Document
    from evals.ingestion.sample import scope_tickers

    db = SessionLocal()
    try:
        rows = db.query(Document.ticker).filter(Document.filing_type == ANNUAL_REPORT_FILING_TYPE).distinct().all()
    finally:
        db.close()
    return draw_unseen((row[0] for row in rows), GOLDEN_TICKERS | SHAPED_THE_CODE | scope_tickers("holdout"))


def kept_report(ticker: str) -> Optional[ReportRecord]:
    stored: Optional[Dict[str, Any]] = saved_text(RUNS_DIR / f"{ticker}.json")
    if stored is None:
        return None
    return ReportRecord(
        ticker=stored["ticker"], company_name=stored["company_name"], fiscal_year=stored["fiscal_year"],
        report_date=date.fromisoformat(stored["report_date"]), prose_slots=stored["prose_slots"],
        notes=tuple(stored["notes"]), outputs=load_outputs(stored["outputs"]),
    )


def pay_for_report(ticker: str) -> ReportRecord:
    """Runs one full report with the real models (paid) and keeps its outputs on disk."""
    labels = SupervisorExtraction(kind="new_analysis", report_type="full_10k_report", extracted_ticker=ticker)

    async def finished_run():
        async for event in MultiAgentOrchestrator().astream_run(user_query=f"Full report on {ticker}"):
            if event["type"] == "error":
                raise RuntimeError(event["message"])
            if event["type"] == "result":
                return event.get("research_run")

    with patch.object(SupervisorAgent, "_extract_with_llm", return_value=labels):  # routing is graded separately
        run = asyncio.run(finished_run())
    if run is None:
        raise RuntimeError(f"No report was produced for {ticker}.")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"{ticker}.json").write_text(json.dumps({
        "ticker": run.context.ticker, "company_name": run.context.company_name, "fiscal_year": run.context.fiscal_year,
        "report_date": date.today().isoformat(), "outputs": dump_outputs(run.outputs), "prose_slots": run.prose_slots,
        "notes": list(run.notes),
    }), encoding="utf-8")
    return kept_report(ticker)
