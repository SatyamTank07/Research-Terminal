"""Does the decision step (layer 6) keep right calculated values and blank wrong ones?

A right example is a calculated pick (parts added up or subtracted) that matches the reviewed key. Real mistakes in
calculated values are rare, so the wrong examples are made from the right ones, each as a bad rule could have built it:
- "part missing": one of the added parts is left out;
- "extra line": the printed row next to the line is added in;
- "sign flipped": a subtracted part is added;
- "not subtracted": a subtracted part is left out.
A left-out part (added or subtracted) that no shown statement prints is counted apart ("left out, unseen"): nothing
the reviewer reads tells it that the part exists.

Debt is graded as a total, so its two halves count as right only when their sum equals the key within rounding (a
half can be wrong while the total passes the scorecard's band).

Every example goes through the decision step as production runs it, one call per filing and round: the right examples in
the first, the wrong ones after it, one kind per field and round. No confidence call: the step is asked about every
example, doubtful or not.

Usage (inside the backend container; replies cached under evals/.cache/decisions/llm/):
  python -u -m evals.extraction.sum_check [--dev | --all] [--limit N] [--wrong-rounds N] [--count]
--limit keeps the N companies with the most examples (latest filing each); --wrong-rounds caps the calls with wrong
examples per filing; --count prints the examples, calls nothing.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from app.agents.shared.llm_call import complete_once
from app.agents.specialized.financial_auditor.context.tagged.adapter import year_of_period
from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.decide import (
    apply_decisions, decision_prompt, read_decisions,
)
from app.agents.specialized.financial_auditor.context.tagged.maths import tolerance
from app.agents.specialized.financial_auditor.context.tagged.options import build_options
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Candidate, Source, local
from app.config import settings
from app.services.statement_tree import FilingTree, TreeFact, load_tree
from evals.extraction.answer_key import _frozen_key
from evals.extraction.calibration_set import _key_values, _right, filings
from evals.extraction.key_slice import cell_answer
from evals.extraction.llm_cache import cached_llm

MILLION = 1e6
RIGHT = "right"
MISSING, EXTRA, FLIPPED, KEPT_IN = "part missing", "extra line", "sign flipped", "not subtracted"
UNSEEN = "left out, unseen"
WRONG_KINDS = (MISSING, EXTRA, FLIPPED, KEPT_IN, UNSEEN)
DEBT = ("short_term_debt", "long_term_debt")
PARALLEL_CALLS = 6

Key = Tuple[str, str]  # (field, period)
Part = Tuple[float, TreeFact]


@dataclass(frozen=True)
class SumExample:
    field: str
    period: str
    kind: str  # RIGHT or one of WRONG_KINDS
    candidate: Candidate


def is_calculated(candidate: Optional[Candidate]) -> bool:
    return bool(candidate is not None and candidate.source in (Source.SUM, Source.DERIVED) and candidate.parts)


def _built(candidate: Candidate, parts: Sequence[Part]) -> Candidate:
    """The candidate a rule taking these parts would have given, with a reason that names just them."""
    added = ", ".join(local(fact.concept) for sign, fact in parts if sign > 0)
    less = ", ".join(local(fact.concept) for sign, fact in parts if sign < 0)
    return replace(candidate, value=sum(sign * fact.value for sign, fact in parts), source=Source.DERIVED,
                   facts=tuple(fact for _, fact in parts), signs=tuple(sign for sign, _ in parts),
                   reason=f"the sum of {added}" + (f" less {less}" if less else ""))


def shown_on_a_statement(tree: FilingTree, fact: TreeFact) -> bool:
    shown = {chunks[0].chunk_id for chunks in tree.statement_tables.values() if chunks}
    return any(other.chunk_id in shown and other.period_end == fact.period_end and other.value == fact.value
               and other.dimensions == fact.dimensions for other in tree.facts_by_concept.get(fact.concept, []))


def wrong_builds(tree: FilingTree, result: FieldResult) -> Dict[str, Candidate]:
    """kind -> a wrong build of the result's calculated value (the kinds its parts allow)."""
    ours = result.chosen
    parts = list(ours.parts)
    added = [i for i, (sign, _) in enumerate(parts) if sign > 0]
    taken = [i for i, (sign, _) in enumerate(parts) if sign < 0]
    out: Dict[str, Candidate] = {}

    def leave_out(at: int, kind: str) -> None:
        kind = kind if shown_on_a_statement(tree, parts[at][1]) else UNSEEN
        out.setdefault(kind, _built(ours, parts[:at] + parts[at + 1:]))

    if taken:
        at = taken[-1]
        out[FLIPPED] = _built(ours, [(1.0, fact) if i == at else (sign, fact) for i, (sign, fact) in enumerate(parts)])
        leave_out(at, KEPT_IN)
    if len(added) > 1:
        leave_out(added[1], MISSING)
    options = build_options(tree, {(result.field, result.period): result}).get((result.field, result.period))
    rows = [o.candidate.facts[0] for o in options.options if o.candidate and o.candidate.reason == "neighbouring row"
            ] if options else []
    used = {fact.concept for _, fact in parts}
    row = next((fact for fact in rows if fact.concept not in used and fact.value), None)
    if row is not None:
        out[EXTRA] = _built(ours, parts + [(1.0, row)])
    return out


def examples_for(tree: FilingTree, results: Dict[Key, FieldResult], period: str, key: Dict[str, float],
                 debt_key: Optional[float]) -> List[SumExample]:
    """The right calculated picks of the period and their wrong builds. `key`: field -> millions; `debt_key`: the key's
    total debt in millions, or None."""
    debt = [results.get((name, period)) for name in DEBT]
    debt_right = (debt_key is not None and all(r is not None and r.value is not None and r.chosen for r in debt)
                  and abs(sum(r.value for r in debt) - debt_key * MILLION)
                  <= max(tolerance([r.chosen.decimals for r in debt]), 0.0011 * MILLION))
    out: List[SumExample] = []
    for (name, at), result in results.items():
        if at != period or result.status is not Status.PICKED or not is_calculated(result.chosen):
            continue
        if not (debt_right if name in DEBT else name in key and _right(result.value / MILLION, key[name])):
            continue
        out.append(SumExample(name, period, RIGHT, result.chosen))
        out += [SumExample(name, period, kind, candidate) for kind, candidate in wrong_builds(tree, result).items()
                if not _right(candidate.value / MILLION, result.value / MILLION)]
    return out


def rounds(examples: Iterable[SumExample], wrong_rounds: Optional[int] = None) -> List[List[SumExample]]:
    """The examples of a filing in calls: the right ones first, then the wrong ones (at most `wrong_rounds` calls), a
    field at most once a call. The fields start at different kinds, so every call mixes them."""
    by_field: Dict[str, List[SumExample]] = {}
    right: List[SumExample] = []
    for example in examples:
        right.append(example) if example.kind == RIGHT else by_field.setdefault(example.field, []).append(example)
    turned = [found[i % len(found):] + found[:i % len(found)] for i, found in enumerate(by_field.values())]
    wrong = [[found[i] for found in turned if i < len(found)] for i in range(max(map(len, turned), default=0))]
    return ([right] if right else []) + wrong[:wrong_rounds]


def _outcome(example: SumExample, final: FieldResult) -> str:
    if final.value is None:
        return "blanked"
    return "kept" if abs(final.value - example.candidate.value) < 0.5 else "switched"


def ask(tree: FilingTree, results: Dict[Key, FieldResult], examples: Sequence[SumExample], model: str, llm
        ) -> List[Tuple[SumExample, str, str]]:
    """One call: every example in place of its field's pick. (example, outcome, the reviewer's reason)."""
    trial = dict(results)
    for e in examples:
        trial[(e.field, e.period)] = replace(results[(e.field, e.period)], value=e.candidate.value,
                                             chosen=e.candidate, rejected=())
    keys = [(e.field, e.period) for e in examples]
    built = build_options(tree, {key: trial[key] for key in keys})
    options = {key: built[key] for key in keys if key in built}
    decisions = read_decisions(llm(model, decision_prompt(tree, options)), options)
    out = []
    for e in examples:
        key = (e.field, e.period)
        if key in options:
            final = apply_decisions(tree, trial, {key: decisions[key]}, options)[key]
            out.append((e, _outcome(e, final), decisions[key].reason))
    return out


def load(ticker: str, fiscal_year: int) -> Optional[Tuple[FilingTree, Dict[Key, FieldResult], List[SumExample]]]:
    tree = load_tree(ticker, fiscal_year)
    period = next((p for p, year in year_of_period(tree, fiscal_year).items() if year == fiscal_year), None) if tree else None
    if period is None:
        return None
    results = resolve_filing(tree, [period], backup_candidates)
    cell = (_frozen_key().get((ticker, fiscal_year)) or {}).get("total_debt")
    answer, unclear = cell_answer(cell, "key") if cell is not None else (None, True)
    debt = answer.value if answer is not None and not unclear else None
    return tree, results, examples_for(tree, results, period, _key_values(ticker, fiscal_year), debt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dev", action="store_true", help="Use the dev set (default: eval).")
    parser.add_argument("--all", action="store_true", help="Use both sets.")
    parser.add_argument("--limit", type=int, help="Only the N companies with the most examples, latest filing each.")
    parser.add_argument("--wrong-rounds", type=int, help="At most N calls with wrong examples per filing.")
    parser.add_argument("--count", action="store_true", help="Print the examples and calls, ask nothing.")
    args = parser.parse_args()

    names = ("eval", "dev") if args.all else ("dev",) if args.dev else ("eval",)
    keys = sorted({k for name in names for k in filings(name)})
    if args.limit:
        keys = sorted({ticker: (ticker, year) for ticker, year in keys}.values())
    with ThreadPoolExecutor(PARALLEL_CALLS) as pool:
        loaded = [(k, found) for k, found in zip(keys, pool.map(lambda k: load(*k), keys)) if found and found[2]]
        if args.limit:
            loaded = sorted(sorted(loaded, key=lambda item: -len(item[1][2]))[:args.limit])
        calls = [(k, tree, results, group) for k, (tree, results, examples) in loaded
                 for group in rounds(examples, args.wrong_rounds)]
        counts = Counter(e.kind for *_, group in calls for e in group)
        print(f"{len(loaded)} filings, {len(calls)} calls, examples: {dict(counts)}")
        if args.count:
            return
        model = settings.EXTRACTION_DECISION_MODEL
        llm = lambda m, prompt: cached_llm(m, prompt, llm=complete_once)
        asked = list(pool.map(lambda c: (c[0], ask(c[1], c[2], c[3], model, llm)), calls))

    tally: Counter = Counter()
    for (ticker, year), found in asked:
        for example, outcome, reason in found:
            tally[(example.kind, outcome)] += 1
            print(f"{ticker} {year} {example.field:<30} {example.kind:<23} {outcome:<9} "
                  f"{example.candidate.value / MILLION:>12,.1f}  {reason}")
    print()
    for kind in (RIGHT,) + WRONG_KINDS:
        total = sum(n for (k, _), n in tally.items() if k == kind)
        print(f"{kind:<24} n={total:<4}" + "  ".join(f"{o} {tally[(kind, o)]}" for o in ("kept", "blanked", "switched")))


if __name__ == "__main__":
    main()
