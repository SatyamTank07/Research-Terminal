"""Sends the routing cases to the real model, plays them on the fixed desk and scores them.

By default nothing is paid: replies already on disk are graded and the missing calls are counted. `--pay` makes them.
Every run of a case is a call of its own (two when the message sets a valuation input), and a case is right only when all its runs are. The sealed set prints totals
only and is run once, after the router was changed.

Usage (inside the backend container):
    docker exec finance_agent python -m evals.routing.run                          # dry run: counts the calls
    docker exec finance_agent python -m evals.routing.run --pay                    # one run per case (paid)
    docker exec finance_agent python -m evals.routing.run --runs 3 --pay --save-baseline   # the baseline (paid)
    docker exec finance_agent python -m evals.routing.run --sealed --runs 3 --pay  # the final check (paid)
"""

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.supervisor import SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.valuation_parameters import InputChanges
from app.services.langfuse_service import flush_langfuse, is_langfuse_configured
from evals.chat.calls import KeptCalls, NotPaidYet
from evals.chat.tracing import SESSION_ID, traced
from evals.routing.cases import OPEN_CASES, SEALED_CASES, Case, history, load_cases
from evals.routing.grade import FieldGrade, grade_case
from evals.routing.play import inputs_prompt, play
from evals.routing.score import changes, misses, score, to_baseline, worst_of
from evals.routing.world import CHATS

BASELINE = Path(__file__).resolve().parents[1] / "baselines" / "routing.json"
WORKERS = 6  # parallel calls; the gateway rate limit is far above this


@dataclass(frozen=True)
class Reply:
    """`paid` False: a call is not on disk and not paid for. On a paid one, `labels` None means the routing call failed,
    as it can in the app; `inputs` None that the valuation inputs were not read, or that reading them failed."""

    paid: bool
    labels: Optional[SupervisorExtraction] = None
    inputs: Optional[InputChanges] = None
    error: Optional[Exception] = None

    def read(self, prompt: str) -> InputChanges:
        if self.inputs is None:
            raise self.error or RuntimeError("the valuation inputs were not read")
        return self.inputs


def ask(case: Case, run: int, calls: KeptCalls) -> Reply:
    agent, messages, session = SupervisorAgent(), history(case), CHATS[case.chat].session
    prompt = render_prompt("supervisor", "prompt_supervisor.j2", active_session=session)
    inputs = [agent.model_name, prompt, messages, SupervisorExtraction.model_json_schema(), f"routing run {run}"]
    try:
        reply = calls.get(inputs, lambda: traced(
            f"routing {case.id} run {run}", lambda callbacks: agent._extract_with_llm(
                case.text, messages=messages, active_session=session, callbacks=callbacks)).model_dump_json())
    except NotPaidYet:
        return Reply(paid=False)
    except Exception as e:  # not kept on disk, so the next paid run asks again
        return Reply(paid=True, error=e)
    return Reply(True, SupervisorExtraction.model_validate_json(reply))


def ask_inputs(case: Case, run: int, prompt: str, reply: Reply, calls: KeptCalls) -> Reply:
    """Adds the reply of the second call, the one that reads the valuation inputs."""
    agent = SupervisorAgent()
    inputs = [agent.model_name, prompt, InputChanges.model_json_schema(), f"inputs run {run}"]
    try:
        read = calls.get(inputs, lambda: traced(
            f"inputs {case.id} run {run}", lambda callbacks: agent._run_inputs_llm(prompt, callbacks)).model_dump_json())
    except NotPaidYet:
        return Reply(paid=False)
    except Exception as e:
        return replace(reply, error=e)
    return replace(reply, inputs=InputChanges.model_validate_json(read))


def grade_all(cases: Sequence[Case], runs: int, calls: KeptCalls) -> "Graded":
    """Only the cases whose every run has a reply are graded. The calls run side by side, the playing does not."""
    asked = [(case, run) for case in cases for run in range(1, runs + 1)]
    with ThreadPoolExecutor(WORKERS) as pool:
        replies = list(pool.map(lambda pair: ask(*pair, calls), asked))
        prompts = [inputs_prompt(case, reply.labels) if reply.labels else None for (case, _), reply in zip(asked, replies)]
        replies = list(pool.map(
            lambda one: ask_inputs(*one[0], one[1], one[2], calls) if one[1] else one[2], zip(asked, prompts, replies)))
    graded: Dict[str, Dict[str, FieldGrade]] = {}
    unsteady: List[str] = []
    errors = [reply.error for reply in replies if reply.error is not None]
    if errors and all(reply.labels is None for reply in replies if reply.paid):
        return Graded({}, [], errors)  # nothing got through, which says nothing about the router
    for n, case in enumerate(cases):
        mine = replies[n * runs:(n + 1) * runs]
        if not all(reply.paid for reply in mine):
            continue
        outcomes = [play(case, reply.labels, reply.read) for reply in mine]
        each_run = [grade_case(case, outcome) for outcome in outcomes]
        if any(one != each_run[0] for one in each_run):
            unsteady.append(case.id)
        graded[case.id] = worst_of(each_run)
    return Graded(graded, unsteady, errors)


@dataclass(frozen=True)
class Graded:
    cases: Dict[str, Dict[str, FieldGrade]]
    unsteady: List[str]  # graded differently from run to run
    errors: List[Exception]  # one per call that failed


def report(graded: Graded, cases: Sequence[Case], sealed: bool) -> List[str]:
    """The lines to print; of a sealed set the totals only."""
    lines = [f"{len(graded.cases)} of {len(cases)} cases graded."]
    reasons = Counter(_reason(error, sealed) for error in graded.errors)
    lines += [f"FAILED CALLS: {count} x {reason}" for reason, count in reasons.most_common()]
    if not graded.cases:
        return lines
    lines += [one.describe() for one in score(graded.cases)]
    lines.append(f"Graded differently from run to run: {len(graded.unsteady)}.")
    if sealed:
        return [*lines, "Sealed set: only the totals are shown."]
    texts = {case.id: case.text for case in cases}
    for case_id, fields in misses(graded.cases).items():
        lines.append(f"  {case_id} '{texts[case_id]}'" + (" (not every run)" if case_id in graded.unsteady else ""))
        lines += [f"      {name}: {detail}" for name, detail in fields.items()]
    if BASELINE.exists():
        lines += ["Against the baseline:", *(changes(graded.cases, json.loads(BASELINE.read_text())) or ["no change"])]
    return lines


def _reason(error: Exception, sealed: bool) -> str:
    """The error in one line; of a sealed set only its kind, because an error text can repeat the message."""
    kind = " ".join(str(part) for part in (type(error).__name__, getattr(error, "status_code", None)) if part)
    return kind if sealed else f"{kind}: {str(error)[:200]}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pay", action="store_true", help="make the missing calls (paid)")
    parser.add_argument("--runs", type=int, default=1, help="runs per case (default 1; 3 for a baseline or final check)")
    parser.add_argument("--sealed", action="store_true", help="the sealed set: once, when the router is final")
    parser.add_argument("--save-baseline", action="store_true", help="keep the scores of the open set in git")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    if args.sealed and args.save_baseline:
        parser.error("the baseline holds the open set only: it names the cases that miss")
    logging.disable(logging.CRITICAL)  # the Supervisor logs the message it routes

    cases = load_cases(SEALED_CASES if args.sealed else OPEN_CASES)
    calls = KeptCalls(pay=args.pay)
    graded = grade_all(cases, args.runs, calls)
    print("\n".join(report(graded, cases, args.sealed)))
    print(f"Calls: {calls.describe()}")
    if calls.called and is_langfuse_configured():
        flush_langfuse()
        print(f"Langfuse session: {SESSION_ID}")
    if args.save_baseline:
        if len(graded.cases) < len(cases) or graded.errors:
            print("Baseline NOT saved: some cases have no usable reply yet.")
            return 1
        baseline = to_baseline(graded.cases, SupervisorAgent().model_name, args.runs)
        BASELINE.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"Baseline saved: {BASELINE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
