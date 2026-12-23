"""Layer 6, decision: one strong-LLM call per filing for the picks the confidence step flagged. The LLM chooses among
the printed options (or answers "gap"); code turns the choice into keep / switch / gap and stands behind a switch only
when the maths confirms it.

- The LLM reads the statements as printed and, per flagged field, its definition and options. It is not told which
  option is ours, nor any maths result or status, so it cannot simply rubber-stamp the pick.
- An option we calculated is shown with its parts: each one's sign, printed name, amount and place. When no option asked
  about is calculated, the prompt says nothing of calculations.
- Choosing our option, or an option with our value, keeps the pick. "gap", "none of these", an unknown option or a
  missing answer makes it a gap ("gap: low confidence"); flagged picks are never kept by default.
- A switch takes the option's printed candidate, then every switch of the period is re-checked with the identities
  (balance, gross profit, attributable net income, pretax less tax, the cash roll, EPS, the share band). A switch
  stands only when a check that holds confirms it with terms that are all unswitched picks or helper lines, so two
  switches can never vouch for each other; a switch that breaks a check, or that nothing confirms, is a gap. The
  company's calculation links are not used to confirm: they add up printed lines whichever field reads them, so they
  cannot say which line is the field.
- If the call fails, every flagged pick becomes a gap ("decision not run"); unflagged picks are never touched.
"""

import json
import logging
import re
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple

from app.agents.shared.llm_call import complete_once, parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.financial_auditor.context.tagged.confidence import (
    STATEMENTS, Confidence, amount_text, option_text, question_id, shared_text,
)
from app.agents.specialized.financial_auditor.context.tagged.definitions import FIELD_DEFINITIONS
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.maths import (
    CheckResult, helper_values, identity_checks, tolerance,
)
from app.agents.specialized.financial_auditor.context.tagged.options import FieldOptions, Option
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Status
from app.agents.specialized.financial_auditor.context.tagged.roles import Source, local
from app.services.statement_tree import FilingTree, TreeFact

logger = logging.getLogger("finance_agent.auditor.decide")

KEEP, SWITCH, GAP = "keep", "switch", "gap"
DECISION_NOT_RUN = "decision not run"
MAX_TOKENS = 4000
REASON_CHARS = 200

Key = Tuple[str, str]  # (field, period)
Llm = Callable[..., str]


@dataclass(frozen=True)
class Decision:
    action: str  # KEEP | SWITCH | GAP
    option_id: Optional[str]  # the option switched to (SWITCH only)
    reason: str  # the LLM's own words, for provenance only


def printed_on(tree: FilingTree, fact: TreeFact) -> Optional[str]:
    """The title of the shown statement that prints the fact's amount, None when only a note does."""
    same = {other.chunk_id for other in tree.facts_by_concept.get(fact.concept, [])
            if other.period_end == fact.period_end and other.value == fact.value and other.dimensions == fact.dimensions}
    for kind, title in STATEMENTS:
        chunks = tree.statement_tables.get(kind) or []
        if chunks and chunks[0].chunk_id in same:
            return title
    return None


def calculation_lines(tree: FilingTree, option: Option) -> List[str]:
    """One line per part of a calculated option ("+ Short-term debt: 219,930,000 (Balance sheet)"); none for a printed
    amount, or when the parts do not add up to the option's amount."""
    candidate = option.candidate
    if candidate is None or candidate.source not in (Source.SUM, Source.DERIVED):
        return []
    lines = []
    for sign, fact in candidate.parts:
        members = ", ".join(local(member) for member in fact.dimensions.values())
        name = (fact.row_label or local(fact.concept)) + (f" [{members}]" if members else "")
        place = printed_on(tree, fact) or f"a note, tagged {local(fact.concept)}"
        term = sign * fact.value
        lines.append(f"{'-' if term < 0 else '+'} {name}: {amount_text(abs(term))} ({place})")
    return lines


def decision_prompt(tree: FilingTree, flagged: Mapping[Key, FieldOptions]) -> str:
    """The user prompt: the printed statements, then per flagged field its definition and options (ours unmarked)."""
    questions = [{"id": question_id(o.field, o.period), "field": o.field, "period": o.period,
                  "definition": FIELD_DEFINITIONS.get(o.field, ""),
                  "options": [{"id": option.id, "text": option_text(option), "parts": calculation_lines(tree, option)}
                              for option in o.options]}
                 for o in flagged.values()]
    calculated = any(option["parts"] for question in questions for option in question["options"])
    return render_prompt("financial_auditor", "context/tagged/decide.j2",
                         statements=shared_text(tree, ()), questions=questions, calculated=calculated)


def _option(options: FieldOptions, option_id: str) -> Optional[Option]:
    return next((o for o in options.options if o.id == option_id), None)


def _short(text: object) -> str:
    return " ".join(str(text or "").split())[:REASON_CHARS]


def _answer_objects(reply: str) -> list:
    """The answers of a reply: its `answers` list, else every flat JSON object in the text that carries an id (a reply
    whose JSON is broken, say a missing comma, then loses only the answers it garbled)."""
    answers = parse_json_content(reply).get("answers")
    if isinstance(answers, list):
        return answers
    found = []
    for text in re.findall(r"\{[^{}]*\}", reply if isinstance(reply, str) else ""):
        try:
            item = json.loads(text)
        except ValueError:
            continue
        if isinstance(item, dict) and "id" in item:
            found.append(item)
    return found


def read_decisions(reply: str, flagged: Mapping[Key, FieldOptions]) -> Dict[Key, Decision]:
    """(field, period) -> decision for every flagged pick; anything unreadable, missing or unknown is a gap."""
    answers = _answer_objects(reply)
    by_id: Dict[str, dict] = {}
    for answer in answers:
        if isinstance(answer, dict) and isinstance(answer.get("id"), str):
            by_id.setdefault(answer["id"], answer)
    out: Dict[Key, Decision] = {}
    for key, options in flagged.items():
        answer = by_id.get(question_id(options.field, options.period))
        if answer is None:
            out[key] = Decision(GAP, None, "no answer")
            continue
        reason = _short(answer.get("reason"))
        choice = str(answer.get("choice", "")).strip().strip("[]")
        option = _option(options, choice)
        if option is None or option.is_none:
            out[key] = Decision(GAP, None, reason or f"no printed option chosen ({_short(choice) or 'empty'})")
        elif option.id == options.ours_id:
            out[key] = Decision(KEEP, None, reason)
        else:
            out[key] = Decision(SWITCH, option.id, reason)
    return out


def _equal(option: Option, result: FieldResult) -> bool:
    decimals = [option.candidate.decimals if option.candidate else None,
                result.chosen.decimals if result.chosen else None]
    return result.value is not None and abs(option.value - result.value) <= tolerance(decimals) + 1e-9


def _gap(result: FieldResult, why: str) -> FieldResult:
    return replace(result, value=None, status=Status.GAP_LOW_CONFIDENCE, reason=f"decision: {why}")


def _note(result: FieldResult, note: str) -> FieldResult:
    return replace(result, reason=f"{result.reason}; {note}" if result.reason else note)


def _recheck(tree: FilingTree, period: str, results: Mapping[Key, FieldResult], switched: Set[str]
             ) -> Dict[str, Tuple[List[str], List[str]]]:
    """Switched field -> (checks that confirm it, checks it breaks), with every picked value of the period in."""
    numbers = dict(helper_values(tree, period))
    for (name, at), result in results.items():
        if at == period and result.status is Status.PICKED and result.value is not None:
            numbers[name] = (result.value, result.chosen.decimals if result.chosen else None)
    checks = identity_checks(numbers, period)
    out = {}
    for name in switched:
        mine = [c for c in checks if name in c.names]
        confirms = [c.name for c in mine if c.result is CheckResult.HELD
                    and not any(other in switched for other in c.names if other != name and other in FIELD_ROLES)]
        breaks = [c.name for c in mine if c.result is CheckResult.BROKEN]
        out[name] = (confirms, breaks)
    return out


def apply_decisions(tree: FilingTree, results: Mapping[Key, FieldResult], decisions: Mapping[Key, Decision],
                    options: Mapping[Key, FieldOptions]) -> Dict[Key, FieldResult]:
    """The results with every decision applied; results without a decision are returned as they were."""
    out = dict(results)
    switched: Dict[str, Set[str]] = {}  # period -> switched fields
    for key, decision in decisions.items():
        result = out[key]
        if decision.action == GAP:
            out[key] = _gap(result, f"gap ({decision.reason})" if decision.reason else "gap")
            continue
        option = _option(options[key], decision.option_id) if decision.action == SWITCH else None
        if decision.action == KEEP or (option is not None and _equal(option, result)):
            out[key] = _note(result, f"decision: kept ({decision.reason})" if decision.reason else "decision: kept")
            continue
        if option is None or option.is_none or option.candidate is None:
            out[key] = _gap(result, "the chosen option is not a printed amount")
            continue
        out[key] = replace(result, value=option.candidate.value, chosen=option.candidate,
                           rejected=tuple(c for c in (result.chosen,) + result.rejected
                                          if c is not None and c is not option.candidate),
                           reason=f"decision: switched to '{' / '.join(option.labels)}' ({decision.reason})")
        switched.setdefault(key[1], set()).add(key[0])

    for period, names in switched.items():
        verdicts = _recheck(tree, period, out, names)
        for name, (confirms, breaks) in verdicts.items():
            key = (name, period)
            if breaks:
                out[key] = _gap(out[key], f"a switch the maths breaks ({', '.join(breaks)})")
            elif not confirms:
                out[key] = _gap(out[key], "a switch no maths check with unswitched values confirms")
            else:
                out[key] = _note(out[key], f"held: {', '.join(confirms)}")
    return out


def decide_filing(tree: FilingTree, results: Mapping[Key, FieldResult], options: Mapping[Key, FieldOptions],
                  confidences: Mapping[Key, Confidence], *, model: str, llm: Llm = complete_once
                  ) -> Dict[Key, FieldResult]:
    """The filing's results after one decision call over its flagged picks (no flag, no call)."""
    flagged = {key: options[key] for key, confidence in confidences.items()
               if confidence.flagged and key in options and key in results
               and results[key].status is Status.PICKED}
    if not flagged:
        return dict(results)
    try:
        reply = llm(model, decision_prompt(tree, flagged), max_tokens=MAX_TOKENS, json_mode=True)
    except Exception as exc:  # any failure: flagged picks are not trusted, the rest stand
        logger.warning("%s: %s", DECISION_NOT_RUN, type(exc).__name__)
        out = dict(results)
        for key in flagged:
            out[key] = _gap(results[key], DECISION_NOT_RUN)
        return out
    return apply_decisions(tree, results, read_decisions(reply, flagged), options)
