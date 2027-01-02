"""The calibration question set for extraction confidence (layer 5): right and wrong picks on filings the key grades.

For every graded field of an eval or dev filing whose tagged pick matches the reviewed key:
- one right example ("pick"): the question as production asks it, read at our pick;
- one wrong example per rejected candidate off the key ("rejected"): the same question, read at that candidate;
- one wrong example for the names extractor's value when it is off the key ("names"): its value is an option (an
  existing one when equal, else added before "none" with the printed row it came from; no row label, skipped);
- one wrong example per remaining option off the key ("neighbour"): a printed row near our line, read as if we had
  picked it. Real mistakes are rare, so these stand in for the commonest one (the row next door); the real ones
  ("rejected", "names") stay a kind of their own, so the report can score them apart.

A field whose pick misses the key gives no example: the right answer must be among the options. Fields the key grades
as a sum of several extraction keys (total debt) are skipped, since the key cannot say which part is right. Options keep
statement order, as in production: the question never marks our pick, so a right and a wrong example of one field are
the same question read at different options.

Usage (inside the backend container): python -m evals.extraction.calibration_set [--dev]   (prints counts only)
"""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from app.agents.specialized.financial_auditor.context.tagged.adapter import year_of_period
from app.agents.specialized.financial_auditor.context.tagged.backup import backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.options import FieldOptions, Option, build_options, option_id
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, resolve_filing
from app.services.statement_tree import FilingTree, load_tree
from evals.extraction.answer_key import _frozen_key
from evals.extraction.compare import Band, grade
from evals.extraction.filing_check import GROUPS, names_extraction
from evals.extraction.key_slice import cell_answer
from evals.ingest_eval_set import DEV_SET, EVAL_SET

MILLION = 1e6


@dataclass(frozen=True)
class Example:
    ticker: str
    fiscal_year: int
    field: str
    period: str
    options: FieldOptions  # `ours_id` is the option this example reads
    right: bool
    kind: str  # pick | rejected | names | neighbour


def graded_fields() -> Dict[str, str]:
    """Key field name -> the one extraction key it grades (fields graded as a sum of keys are left out)."""
    out = {}
    for fields in GROUPS.values():
        for field in fields:
            keys = field.our_keys or (field.name,)
            if len(keys) == 1:
                out[field.name] = keys[0]
    return out


def _right(value: Optional[float], key: float) -> bool:
    return value is not None and grade(value, key).band is Band.PASS


def _with_names_option(options: FieldOptions, value: float, label: str) -> FieldOptions:
    *rows, none = options.options
    added = Option("", value * MILLION, (label,), None)
    ordered = rows + [added, none]
    relabelled = [replace(option, id=option_id(i)) for i, option in enumerate(ordered)]
    ours = next(new.id for old, new in zip(ordered, relabelled) if old.is_ours)
    return FieldOptions(options.field, options.period, tuple(relabelled), ours)


def examples_for(ticker: str, fiscal_year: int, tree: FilingTree, period: str,
                 results: Dict[Tuple[str, str], FieldResult], key: Dict[str, float],
                 names: Dict[str, Tuple[Optional[float], str]]) -> Tuple[List[Example], Counter]:
    """`key`: extraction field -> the key's value in millions (graded cells only). `names`: extraction field ->
    (the names extractor's value in millions, its printed row label). Returns the examples and why others were
    skipped."""
    examples: List[Example] = []
    skipped: Counter = Counter()
    built = build_options(tree, results)
    for field, key_value in key.items():
        options = built.get((field, period))
        if options is None:
            skipped["no pick"] += 1
            continue
        ours = next(o for o in options.options if o.id == options.ours_id)
        if not _right(ours.value / MILLION, key_value):
            skipped["pick not right"] += 1
            continue
        examples.append(Example(ticker, fiscal_year, field, period, options, True, "pick"))

        used = set()
        rejected_values = [c.value / MILLION for c in results[(field, period)].rejected]
        for option in options.options:
            if option.is_ours or option.is_none or _right(option.value / MILLION, key_value):
                continue
            if any(_right(option.value / MILLION, v) for v in rejected_values if v):
                examples.append(Example(ticker, fiscal_year, field, period,
                                        replace(options, ours_id=option.id), False, "rejected"))
                used.add(option.id)

        names_value, label = names.get(field, (None, ""))
        if names_value is not None and not _right(names_value, key_value):
            same = next((o for o in options.options if not o.is_none and _right(o.value / MILLION, names_value)
                         and not _right(o.value / MILLION, key_value)), None)
            if same is not None:
                if same.id not in used:
                    examples.append(Example(ticker, fiscal_year, field, period,
                                            replace(options, ours_id=same.id), False, "names"))
                    used.add(same.id)
            elif not label:
                skipped["names without a row label"] += 1
            else:
                with_names = _with_names_option(options, names_value, label)
                added = with_names.options[-2].id
                examples.append(Example(ticker, fiscal_year, field, period,
                                        replace(with_names, ours_id=added), False, "names"))

        for option in options.options:
            if (option.is_ours or option.is_none or option.id in used
                    or _right(option.value / MILLION, key_value)):
                continue
            examples.append(Example(ticker, fiscal_year, field, period,
                                    replace(options, ours_id=option.id), False, "neighbour"))
    return examples, skipped


def _key_values(ticker: str, fiscal_year: int) -> Dict[str, float]:
    cells = _frozen_key().get((ticker, fiscal_year)) or {}
    out = {}
    for key_field, our_field in graded_fields().items():
        if key_field not in cells:
            continue
        answer, unclear = cell_answer(cells[key_field], "key")
        if answer is not None and not unclear and answer.value is not None:
            out[our_field] = answer.value
    return out


def _names_values(ticker: str, fiscal_year: int) -> Dict[str, Tuple[Optional[float], str]]:
    extraction = names_extraction(ticker, fiscal_year)
    values = {**extraction.annual.get(fiscal_year, {}), **extraction.balance.get(fiscal_year, {})}
    out = {}
    for name, value in values.items():
        labels = extraction.field_provenance.get(f"FY{fiscal_year}.{name}", {}).get("labels") or [""]
        out[name] = (value, labels[0] or "")
    return out


def build_examples(ticker: str, fiscal_year: int) -> Tuple[List[Example], Counter]:
    """Every example of one eval or dev filing (reads the database; no model call)."""
    tree = load_tree(ticker, fiscal_year)
    if tree is None:
        return [], Counter({"no tree": 1})
    period = next((p for p, year in year_of_period(tree, fiscal_year).items() if year == fiscal_year), None)
    if period is None:
        return [], Counter({"no current period": 1})
    results = resolve_filing(tree, [period], backup_candidates)
    return examples_for(ticker, fiscal_year, tree, period, results, _key_values(ticker, fiscal_year),
                        _names_values(ticker, fiscal_year))


def filings(which: str) -> List[Tuple[str, int]]:
    companies = DEV_SET if which == "dev" else EVAL_SET
    return sorted(key for key in _frozen_key() if key[0] in companies)


def build_set(which: str = "eval") -> Tuple[List[Example], Counter]:
    examples: List[Example] = []
    skipped: Counter = Counter()
    for ticker, fiscal_year in filings(which):
        found, why = build_examples(ticker, fiscal_year)
        examples += found
        skipped += why
    return examples, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dev", action="store_true", help="Build the dev set (default: eval).")
    args = parser.parse_args()
    which = "dev" if args.dev else "eval"
    examples, skipped = build_set(which)
    print(f"{which}: {len(filings(which))} filings, {len(examples)} examples")
    print("by kind:", dict(Counter(e.kind for e in examples)))
    wrong = Counter(e.field for e in examples if not e.right)
    print("wrong by field:", dict(sorted(wrong.items())))
    print("skipped:", dict(skipped))


if __name__ == "__main__":
    main()
