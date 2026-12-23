"""Runs a golden scenario through the orchestrator offline and turns the result into a JSON snapshot."""

import asyncio
import contextlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from unittest.mock import patch

from pydantic import BaseModel

from app.agents import MultiAgentOrchestrator
from app.agents.specialized.report_answerer import ReportAnswer
from app.services import research_run_store
from app.services.research_run_store import SavedRun, SavedRunInfo
from tests.golden.offline import GOLDEN_DATE, offline
from tests.golden.scenarios import SCENARIOS, Scenario

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
UPDATE_ENV = "UPDATE_GOLDEN"
USER_ID, CHAT_ID = 1, "golden-chat"
OUTPUT_KEYS = ("business_moat", "financial_audit", "risk_audit", "forecast", "dcf_valuation")
# SSE node names of the agents that run in parallel; their events arrive in completion order.
PARALLEL_NODES = ("business_strategist", "financial_auditor", "risk_analyst")


def _dump(value: Any) -> Any:
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value


def extract_outputs(state: Dict[str, Any]) -> Dict[str, Any]:
    """Agent outputs and turn results from the final run state.

    This is the only place that knows the state's shape; update it when the shape changes, never the snapshots.
    """
    outputs = state.get("outputs") or {}
    final = state.get("final")
    turn = state.get("run")
    report = final if isinstance(final, BaseModel) else None
    answer = final if isinstance(final, ReportAnswer) else None
    sources = report.sources if report is not None else answer.sources if answer is not None else []
    return {
        "routing_plan": _dump(turn.plan) if turn is not None else None,
        **{key: _dump(outputs.get(key)) for key in OUTPUT_KEYS},
        "final_report": _dump(report),
        "conversational_response": answer.content if answer is not None else final if isinstance(final, str) else None,
        "sources": [source.model_dump() for source in sources],
        "updated_session_state": turn.session_update if turn is not None else None,
        "pipeline_notes": [note.message for note in state.get("notes") or []],
        "error_message": None,  # no run ever set one; kept so the snapshots stay byte-identical
    }


def _order_parallel_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Phase-1 agents run in parallel and finish in any order; sort their events by node, in place.

    Each node's own events keep their relative order, and every other event keeps its position.
    """
    slots = [index for index, event in enumerate(events) if event.get("node") in PARALLEL_NODES]
    ordered = sorted((events[index] for index in slots), key=lambda event: PARALLEL_NODES.index(event["node"]))
    result = list(events)
    for index, event in zip(slots, ordered):
        result[index] = event
    return result


def _messages(scenario: Scenario) -> List[Dict[str, str]]:
    return [{"role": "user", "content": scenario.query}]


async def _collect(scenario: Scenario) -> Dict[str, Any]:
    orchestrator = MultiAgentOrchestrator()
    turn = dict(user_query=scenario.query, messages=_messages(scenario), session_state=scenario.session_state,
                user_id=USER_ID, conversation_id=CHAT_ID)
    state = await orchestrator.arun(**turn)
    # The result event's final_report and research_run duplicate the outputs above, so they are left out.
    events = [
        {key: value for key, value in event.items() if key not in ("final_report", "research_run")}
        async for event in orchestrator.astream_run(**turn)
    ]
    return {"scenario": scenario.name, "outputs": extract_outputs(state), "events": _order_parallel_events(events)}


@contextlib.contextmanager
def saved_runs(scenario: Scenario) -> Iterator[None]:
    """The saved runs this chat can see: the finished run of `scenario.saved_run`, or none. Never the real table."""
    runs: List[SavedRun] = []
    if scenario.saved_run:
        earlier = SCENARIOS[scenario.saved_run]
        with offline(earlier.structured_responses()):
            run = MultiAgentOrchestrator().run([{"role": "user", "content": earlier.query}]).research_run
        stored = research_run_store.dump_outputs(run.outputs)
        ctx = run.context
        info = SavedRunInfo(id="golden-run", conversation_id=CHAT_ID, ticker=ctx.ticker, company_name=ctx.company_name,
                            fiscal_year=ctx.fiscal_year, route=ctx.route, output_keys=tuple(stored),
                            created_at=datetime(GOLDEN_DATE.year, GOLDEN_DATE.month, GOLDEN_DATE.day))
        runs.append(SavedRun(info, research_run_store.load_outputs(stored), run.prose_slots, run.notes))
    with patch.object(research_run_store, "find_runs", lambda user_id, ticker: [r.info for r in runs]), \
            patch.object(research_run_store, "load_run", lambda run_id: runs[0]):
        yield


def run_scenario(scenario: Scenario) -> Dict[str, Any]:
    with saved_runs(scenario), offline(scenario.structured_responses()):
        snapshot = asyncio.run(_collect(scenario))
    return json.loads(json.dumps(snapshot, sort_keys=True, default=str))  # plain JSON types only


def snapshot_path(name: str) -> Path:
    return SNAPSHOT_DIR / f"{name}.json"


def write_snapshot(name: str, snapshot: Dict[str, Any]) -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(snapshot, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    snapshot_path(name).write_text(text, encoding="utf-8")


def read_snapshot(name: str) -> Dict[str, Any]:
    return json.loads(snapshot_path(name).read_text(encoding="utf-8"))


def first_difference(expected: Any, actual: Any, path: str = "$") -> Optional[str]:
    """Path and values of the first mismatch between two JSON values, or None when they are equal."""
    if type(expected) is not type(actual):
        return f"{path}: type {type(expected).__name__} != {type(actual).__name__} ({expected!r:.200} vs {actual!r:.200})"
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected:
                return f"{path}.{key}: unexpected key (value {actual[key]!r:.200})"
            if key not in actual:
                return f"{path}.{key}: missing key (expected {expected[key]!r:.200})"
            diff = first_difference(expected[key], actual[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(expected, list):
        for index, (want, got) in enumerate(zip(expected, actual)):
            diff = first_difference(want, got, f"{path}[{index}]")
            if diff:
                return diff
        if len(expected) != len(actual):
            return f"{path}: length {len(expected)} != {len(actual)}"
        return None
    if expected != actual:
        return f"{path}: {expected!r:.300} != {actual!r:.300}"
    return None
