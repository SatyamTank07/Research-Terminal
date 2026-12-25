"""Runs full reports with the real models, side by side, with every reply, the market quotes and the date kept."""

import asyncio
import contextlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple, Union
from unittest.mock import patch

from app.agents import MultiAgentOrchestrator
from app.agents.pipeline import orchestrator
from app.agents.pipeline.run_state import FinishedRun
from app.agents.specialized.supervisor import SupervisorAgent, SupervisorExtraction
from app.agents.specialized.valuation_specialist import context as valuation_context
from app.services.research_run_store import OUTPUT_SCHEMAS
from evals.chat.tracing import traced
from evals.grounding.gateway import REPORT, KeptPosts
from evals.grounding.reports import CACHE_DIR, StoredReport, save_report

logger = logging.getLogger("evals.grounding")
WORKERS = 5


def missing_outputs(report: StoredReport) -> List[str]:
    return [key for key in OUTPUT_SCHEMAS if report.outputs.get(key) is None]


@contextlib.contextmanager
def kept_day(pay: bool, folder: Path = CACHE_DIR) -> Iterator[None]:
    """The date and market quotes of the first paid run, for every later one: they stand in the valuation prompt, so a new
    day would make every kept reply behind it useless. A dry run keeps nothing."""
    day_file = folder / "day.txt"
    day = date.fromisoformat(day_file.read_text()) if day_file.exists() else date.today()
    if pay and not day_file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        day_file.write_text(day.isoformat())

    class KeptDate(date):
        @classmethod
        def today(cls) -> date:
            return day

    fetch = valuation_context.fetch_market_context

    def kept_quotes(ticker: str) -> Dict[str, Any]:
        path = folder / "market" / f"{ticker.upper()}.json"
        if path.exists():
            return json.loads(path.read_text())
        quotes = fetch(ticker)
        if pay and quotes["share_price"] is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(quotes))
        return quotes

    with patch.object(orchestrator, "date", KeptDate), \
            patch.object(valuation_context, "fetch_market_context", kept_quotes):
        yield


def produce(tickers: Sequence[str], posts: KeptPosts) -> Tuple[List[StoredReport], Dict[str, str]]:
    """One full report per company: those kept, and why each other one was not. A report is kept only when every call made
    for it got a reply: one written around a failed call says nothing about the model. The replies themselves are kept,
    so trying again pays only for what failed."""
    labels = SupervisorExtraction(kind="new_analysis", topic="whole_company")  # routing has its own evals
    with kept_day(posts.pay), posts.installed(), patch.object(SupervisorAgent, "_extract_with_llm", return_value=labels), \
            ThreadPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(lambda ticker: _attempt(ticker, posts.pay), tickers))
    kept: List[StoredReport] = []
    lost: Dict[str, str] = {}
    for ticker, run in zip(tickers, runs):
        if isinstance(run, Exception):
            lost[ticker] = str(run) or type(run).__name__
        elif not posts.complete(ticker):
            lost[ticker] = "a call got no reply"
        else:
            kept.append(save_report(run))
    return kept, lost


def _attempt(ticker: str, trace: bool) -> Union[FinishedRun, Exception]:
    REPORT.set(ticker)
    try:
        return _run(ticker, trace)
    except Exception as e:  # one company's failure must not cost the others their paid reports
        logger.warning("%s: %r", ticker, e)
        return e


def _run(ticker: str, trace: bool) -> FinishedRun:
    async def finished(callbacks: Any) -> FinishedRun:
        async for event in MultiAgentOrchestrator().astream_run(
            user_query=f"Full report on {ticker}", ticker=ticker, callbacks=callbacks,
        ):
            if event["type"] == "error":
                raise RuntimeError(f"{ticker}: {event['message']}")
            if event["type"] == "result" and event.get("research_run") is not None:
                return event["research_run"]
        raise RuntimeError(f"No report was produced for {ticker}.")

    if not trace:
        return asyncio.run(finished(None))
    return traced(f"grounding {ticker} full report", lambda callbacks: asyncio.run(finished(callbacks)))
