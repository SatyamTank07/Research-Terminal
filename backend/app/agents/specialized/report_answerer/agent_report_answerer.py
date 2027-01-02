"""Report Answerer: answers a question about a company from one finished research run, never from the model's memory.

context (the run's figures, ratings and quotes as slots) -> write (one model call in slots, screened, one repair at
most) -> assemble (fill, cite, say which report it comes from, or say that the report does not hold it).
"""

from typing import Any, Dict, List, Optional, Sequence

from app.agents.shared.llm_call import complete_once
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.report_answerer.assemble import assemble_answer
from app.agents.specialized.report_answerer.context import build_context
from app.agents.specialized.report_answerer.state_report_answerer import ReportAnswer, ReportRecord
from app.agents.specialized.report_answerer.write import write_answer
from app.services.ai_gateway import DEFAULT_CHAT_MODEL

ANSWER_MAX_TOKENS = 1000


class ReportAnswererAgent:
    """Answers one chat question from one saved report."""

    def __init__(self, model_name: str = DEFAULT_CHAT_MODEL):
        self.model_name = model_name

    @staticmethod
    def get_system_prompt(example: str = "revenue_FY2025") -> str:
        return render_prompt("report_answerer", "prompt_report_answerer.j2", example=example)

    def _run_answer_llm(self, prompt: str, system_prompt: str, callbacks: Optional[List[Any]]) -> str:
        return complete_once(self.model_name, prompt, system_prompt=system_prompt, max_tokens=ANSWER_MAX_TOKENS,
                             json_mode=True, callbacks=callbacks)

    def answer(
        self,
        question: str,
        record: ReportRecord,
        messages: Optional[Sequence[Dict[str, Any]]] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> ReportAnswer:
        """`messages` is the chat so far, ending with the question; earlier turns only explain what it refers to."""
        context = build_context(record)
        example = next((fact.id for fact in context.figures), "fact_id")
        system_prompt = self.get_system_prompt(example)
        draft = write_answer(question, record, context, messages=messages,
                             complete=lambda prompt: self._run_answer_llm(prompt, system_prompt, callbacks))
        return assemble_answer(draft, record, context)


__all__ = ["ReportAnswererAgent"]
