"""Asks the question set about the saved reports, with the real model.

By default nothing is paid: replies already on disk are graded and the missing calls are counted. `--pay` makes them.
Must be zero: wrong figures, and answers resting on nothing from the report. Missed answers are only reported.

Usage (inside the backend container):
    docker exec research_terminal_backend python -m evals.chat.run                 # dry run: counts the calls
    docker exec research_terminal_backend python -m evals.chat.run --pay           # the questions (paid)
    docker exec research_terminal_backend python -m evals.chat.run --unseen --pay-reports --pay   # final check, prompts frozen (paid)
"""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

from app.agents.specialized.report_answerer import ReportAnswererAgent, ReportRecord
from app.agents.specialized.report_answerer.assemble import assemble_answer
from app.agents.specialized.report_answerer.context import AnswerContext, build_context
from app.agents.specialized.report_answerer.write import DraftAnswer, write_answer
from app.agents.shared.citations import strip_markers
from app.services.langfuse_service import flush_langfuse, is_langfuse_configured
from evals.chat.calls import KeptCalls, NotPaidYet
from evals.chat.questions import SUMMARY_ORDER, Grade, Question, count_verdicts, grade, questions_for
from evals.chat.reports import OPENED, golden_reports, kept_report, pay_for_reports, unseen_tickers
from evals.chat.tracing import SESSION_ID, traced

WORKERS = 6  # parallel calls; the gateway rate limit is far above this


def ask(question: Question, record: ReportRecord, context: AnswerContext, calls: KeptCalls) -> Optional[DraftAnswer]:
    """The screened draft, or None when a reply is not paid for yet."""
    agent = ReportAnswererAgent()
    system_prompt = agent.get_system_prompt(next((fact.id for fact in context.figures), "fact_id"))
    unpaid: List[str] = []

    def complete(prompt: str) -> str:
        try:
            return calls.get([agent.model_name, system_prompt, prompt],
                             lambda: traced(f"{record.ticker} {question.id}", lambda callbacks: agent._run_answer_llm(
                                 prompt, system_prompt, callbacks)))
        except NotPaidYet as e:
            unpaid.append(str(e))
            raise

    draft = write_answer(question.text, record, context, complete)
    return None if unpaid else draft


def _print_answers(record: ReportRecord, answered: List[Tuple[Grade, DraftAnswer]], context: AnswerContext, show_all: bool) -> None:
    for result, draft in answered:
        if not show_all and result.verdict == "right" and not result.question.read and not result.bare_sentences \
                and not result.odd_labels:
            continue
        print(f"\n[{record.ticker} {result.question.id}] {result.verdict.upper()}: {result.question.text}\n  {result.detail}")
        print("  " + strip_markers(assemble_answer(draft, record, context).content).replace("\n", "\n  "))
        for sentence in result.bare_sentences:
            print(f"  NOTHING BEHIND: {sentence}")
        for label in result.odd_labels:
            print(f"  CHECK THE LABEL: {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pay", action="store_true", help="make the missing question calls (paid)")
    parser.add_argument("--pay-reports", action="store_true", help="run the missing full reports (paid)")
    parser.add_argument("--unseen", action="store_true", help="only the unseen companies: once, when the prompts are final")
    parser.add_argument("--show-all", action="store_true", help="print every answer, not only the ones to look at")
    args = parser.parse_args()
    logging.getLogger("finance_agent").setLevel(logging.ERROR)

    tickers = unseen_tickers() if args.unseen else list(OPENED)
    if args.pay_reports:
        pay_for_reports([ticker for ticker in tickers if kept_report(ticker) is None])
    found = [kept_report(ticker) for ticker in tickers]
    waiting = [ticker for ticker, record in zip(tickers, found) if record is None]
    records = ([] if args.unseen else golden_reports()) + [record for record in found if record is not None]

    calls = KeptCalls(pay=args.pay)
    grades: List[Grade] = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for record in records:
            context = build_context(record)
            asked = questions_for(record, context)
            drafts = list(pool.map(lambda q: ask(q, record, context, calls), asked))
            answered = [(grade(q, d, context), d) for q, d in zip(asked, drafts) if d is not None]
            grades += [g for g, _ in answered]
            _print_answers(record, answered, context, args.show_all)

    print(f"\nCalls: {calls.describe()}")
    if (calls.called or args.pay_reports) and is_langfuse_configured():
        flush_langfuse()
        print(f"Langfuse session: {SESSION_ID}")
    if waiting:
        print(f"Companies without a report yet: {', '.join(waiting)} (one paid full report each, --pay-reports).")
    if grades:
        counts = count_verdicts(grades)
        print(f"Questions: {len(grades)} graded; " + ", ".join(f"{verdict} {counts[verdict]}" for verdict in SUMMARY_ORDER))
        print(f"Sentences with nothing behind them: {sum(len(g.bare_sentences) for g in grades)} (read them above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
