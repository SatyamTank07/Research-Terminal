"""The one node every routed agent runs through: check its inputs, run it, record a failure, report."""

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict, List

from app.agents.pipeline.contract import AgentSkipped, AgentSpec, Conversation, RunNote, Upstream
from app.agents.pipeline.run_state import ResearchRunState
from app.agents.specialized.report_answerer import ReportAnswererAgent
from app.agents.specialized.supervisor import TurnResolution, resolve_turn
from app.services.ai_usage import KeyRefused, calling_agent, label_turn, stop_if_refused
from app.services.run_activity import label_run, record_skipped, recorded_step

logger = logging.getLogger("finance_agent.agents.pipeline")


class RunAborted(RuntimeError):
    """No research output exists, so no report can be written; the run ends with an error event."""


def failure_note(label: str, exc: BaseException) -> str:
    detail = " ".join(str(exc).split())[:240] or type(exc).__name__
    return f"{label} failed ({type(exc).__name__}: {detail}); its section is omitted from this report."


def _update(spec: AgentSpec, output: Any, notes: List[RunNote]) -> Dict[str, Any]:
    update: Dict[str, Any] = {"final": output} if spec.writes_final else {"outputs": {spec.output_key: output}}
    if notes:
        update["notes"] = notes
    return update


def _recorded(agent: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with calling_agent(agent), recorded_step(agent, skips=AgentSkipped):
        try:
            return function(*args, **kwargs)
        finally:
            stop_if_refused()


async def _in_thread(agent: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs an agent's blocking work off the event loop, with the step and its AI calls recorded under its name. A refused
    key ends the run here: most agents answer a failed call with a fallback, which would publish a hollow report."""
    return await asyncio.to_thread(_recorded, agent, function, *args, **kwargs)


def make_agent_node(spec: AgentSpec) -> Callable[[ResearchRunState], Awaitable[Dict[str, Any]]]:
    async def agent_node(state: ResearchRunState) -> Dict[str, Any]:
        run_ctx = state["run"].run_context
        outputs = state.get("outputs") or {}
        notes = tuple(state.get("notes") or [])
        if any(outputs.get(key) is None for key in spec.needs):
            await asyncio.to_thread(record_skipped, spec.name, spec.skip_message)
            return _update(spec, None, [RunNote(agent=spec.name, kind="skipped", message=spec.skip_message)])
        if spec.needs_any and all(outputs.get(key) is None for key in spec.needs_any):
            raise RunAborted(
                f"No research output could be produced for {run_ctx.ticker} FY{run_ctx.fiscal_year}. "
                + " ".join(note.message for note in notes)
            )
        try:
            output = await _in_thread(spec.name, spec.run, run_ctx, Upstream(outputs, spec.declared, notes))
        except KeyRefused:
            raise
        except AgentSkipped as exc:
            if spec.writes_final:
                raise
            return _update(spec, None, [RunNote(agent=spec.name, kind="skipped", message=str(exc))])
        except Exception as exc:
            if spec.writes_final:
                raise
            with calling_agent(spec.name):
                logger.exception(f"[{spec.name}] {run_ctx.ticker} FY{run_ctx.fiscal_year} failed")
            return _update(spec, None, [RunNote(agent=spec.name, kind="failed", message=failure_note(spec.label, exc))])
        return _update(spec, output, [])

    agent_node.__name__ = f"{spec.name}_node"
    return agent_node


def _resolve_and_label(conversation: Conversation) -> TurnResolution:
    turn = resolve_turn(conversation)
    about = turn.run_context or turn.saved_report
    ticker = about.ticker if about else None
    label_turn(turn.route, ticker)
    label_run(turn.route, ticker)
    return turn


async def supervisor_node(state: ResearchRunState) -> Dict[str, Any]:
    """Resolves the chat turn; a turn whose reply is already written stores it as the run's final answer."""
    turn = await _in_thread("supervisor", _resolve_and_label, state["conversation"])
    update: Dict[str, Any] = {"run": turn}
    if turn.parameter_notes:
        update["notes"] = [RunNote(agent="supervisor", kind="parameter", message=m) for m in turn.parameter_notes]
    if turn.run_context is None and turn.saved_report is None:
        update["final"] = turn.conversational_response
    return update


async def report_answerer_node(state: ResearchRunState) -> Dict[str, Any]:
    """Answers a question about a company from the saved report the Supervisor found."""
    conversation = state["conversation"]
    answer = await _in_thread(
        "report_answerer", ReportAnswererAgent().answer, conversation.user_query, state["run"].saved_report,
        messages=conversation.messages, callbacks=conversation.callbacks,
    )
    return {"final": answer}
