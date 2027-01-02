"""The state one research run carries through the graph, and what a finished run leaves; no agent schema here."""

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, List, Optional, Tuple, TypedDict

from app.agents.pipeline.contract import Conversation, RunContext, RunNote
from app.agents.pipeline.grounding import RunGrounding


def merge_outputs(current: Optional[Dict[str, Any]], update: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Parallel agents each add their own key; merging keeps every one of them."""
    return {**(current or {}), **(update or {})}


class ResearchRunState(TypedDict, total=False):
    conversation: Conversation
    run: Any  # the Supervisor's TurnResolution: route, RunContext, session update
    outputs: Annotated[Dict[str, Any], merge_outputs]
    notes: Annotated[List[RunNote], operator.add]
    final: Any  # Final10KResearchReport, a ReportAnswer from a saved report, or the written reply


@dataclass(frozen=True)
class FinishedRun:
    """A run that published a report: what it was about and every output the report was built from."""

    context: RunContext
    outputs: Dict[str, Any]
    prose_slots: Dict[str, str] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()
    grounding: RunGrounding = field(default_factory=RunGrounding)  # what the checks removed on the way
