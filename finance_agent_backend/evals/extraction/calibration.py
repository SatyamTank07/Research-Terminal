"""Calibration of the confidence step (layer 5): how well a decision model's probability of our pick separates the
right picks from the wrong ones on the eval key, and the cut-off to flag with.

Every filing of the calibration set (`calibration_set.py`) is asked as production asks it: one decision call with the
three printed statements and one question per field. Each example reads its own option from that answer (a right
example our pick, a wrong one the option it stands for). An example is flagged when another option is on top, when the
model gave no answer, or when its probability is under the cut-off. The cut-off is the lowest one that flags at least
90% of the wrong examples; the cost is the share of right examples it also flags. Real mistakes ("rejected", "names")
are reported apart from the neighbouring rows that stand in for them.

Usage (inside the backend container; answers cached under evals/.cache/decisions/):
  python -u -m evals.extraction.calibration [--models a b ...] [--dev] [--cutoff X] [--save]
"""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor.context.tagged.confidence import (
    MAX_TEXT_CHARS, NO_ANSWER, OTHER_ON_TOP, has_statements, question_id, questions_for, read_confidence,
    shared_text, text_size,
)
from app.agents.specialized.financial_auditor.context.tagged.options import FieldOptions
from app.services.ai_gateway import DecisionError, evaluate_choices
from app.services.statement_tree import FilingTree, load_tree
from evals.extraction.calibration_set import Example, build_set

CANDIDATE_MODELS = ("typesafe-ai/jev-1.14.0", "google/gemini-decision-2", "openai/gpt-6-luna-decisions",
                    "microsoft/decision-1.1")
WRONG_FLAGGED_TARGET = 0.9
BINS = 5
REAL_MISTAKES = ("rejected", "names")
CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "decisions"
SAVED = Path(__file__).resolve().parents[1] / "baselines" / "confidence.json"
PARALLEL_CALLS = 4

Filing = Tuple[str, int]


@dataclass(frozen=True)
class Scored:
    right: bool
    kind: str
    probability: float  # of the option the example reads
    always_flagged: bool  # another option on top, or no answer: flagged whatever the cut-off


@dataclass
class ModelResult:
    model: str
    scored: List[Scored] = field(default_factory=list)
    not_run: int = 0  # filings with no printed statement or text too large for the window
    failed: bool = False
    error: str = ""


def is_flagged(item: Scored, cutoff: float) -> bool:
    return item.always_flagged or item.probability < cutoff


def flagged_share(scored: Sequence[Scored], cutoff: float, *, right: bool, kinds: Sequence[str] = ()) -> float:
    pool = [s for s in scored if s.right is right and (not kinds or s.kind in kinds)]
    return sum(is_flagged(s, cutoff) for s in pool) / len(pool) if pool else 0.0


def cutoff_for(scored: Sequence[Scored], target: float = WRONG_FLAGGED_TARGET) -> float:
    """The lowest cut-off at which at least `target` of the wrong examples are flagged (0.0 if already met)."""
    wrong = [s for s in scored if not s.right]
    if not wrong:
        return 0.0
    needed = math.ceil(target * len(wrong) - 1e-9) - sum(s.always_flagged for s in wrong)
    if needed <= 0:
        return 0.0
    probabilities = sorted(s.probability for s in wrong if not s.always_flagged)
    return round(probabilities[needed - 1] + 1e-6, 6)  # flagged means strictly under the cut-off


def bins(scored: Sequence[Scored], count: int = BINS) -> List[dict]:
    """Equal-width bins of the predicted probability: count, mean predicted, actual share right."""
    rows = []
    for i in range(count):
        low, high = i / count, (i + 1) / count
        inside = [s for s in scored if low <= s.probability < high or (i == count - 1 and s.probability >= high)]
        rows.append({"bin": f"{low:.1f}-{high:.1f}", "count": len(inside),
                     "predicted": sum(s.probability for s in inside) / len(inside) if inside else None,
                     "actual": sum(s.right for s in inside) / len(inside) if inside else None})
    return rows


def auroc(scored: Sequence[Scored]) -> Optional[float]:
    """Chance that a random right example has a higher probability than a random wrong one (ties count half)."""
    right = [s.probability for s in scored if s.right]
    wrong = [s.probability for s in scored if not s.right]
    if not right or not wrong:
        return None
    wins = sum((r > w) + 0.5 * (r == w) for r in right for w in wrong)
    return wins / (len(right) * len(wrong))


def _calls(examples: Sequence[Example]) -> List[Dict[Tuple[str, str], FieldOptions]]:
    """The questions of one filing: production's (one per field, from the right examples), then a second set for names
    mistakes that added an option."""
    base = {(e.field, e.period): e.options for e in examples if e.kind == "pick"}
    extra = {}
    for e in examples:
        key = (e.field, e.period)
        if key in base and e.options.options != base[key].options:
            extra[key] = e.options
    return [calls for calls in (base, extra) if calls]


def _score_filing(model: str, tree: FilingTree, examples: Sequence[Example], client, cache_dir: Optional[Path]
                  ) -> Optional[List[Scored]]:
    """None when production would not run the call (no printed statement, text too large); raises DecisionError."""
    if not has_statements(tree):
        return None
    out: List[Scored] = []
    for asked in _calls(examples):
        text = shared_text(tree, (options.field for options in asked.values()))
        questions = questions_for(asked)
        if text_size(text, questions) > MAX_TEXT_CHARS:
            return None
        answers = client(model, text, questions, cache_dir=cache_dir)
        for e in examples:
            options = asked.get((e.field, e.period))
            if options is None or options.options != e.options.options:
                continue
            confidence = read_confidence(answers.get(question_id(e.field, e.period)), e.options.ours_id, 0.0)
            out.append(Scored(e.right, e.kind, confidence.probability, confidence.reason in (OTHER_ON_TOP, NO_ANSWER)))
    return out


def score_model(model: str, trees: Mapping[Filing, FilingTree], examples: Sequence[Example], *,
                client=evaluate_choices, cache_dir: Optional[Path] = None) -> ModelResult:
    by_filing: Dict[Filing, List[Example]] = {}
    for e in examples:
        by_filing.setdefault((e.ticker, e.fiscal_year), []).append(e)
    result = ModelResult(model)
    jobs = [(trees[f], found) for f, found in sorted(by_filing.items()) if f in trees]
    try:
        with ThreadPoolExecutor(max_workers=PARALLEL_CALLS) as pool:
            for scored in pool.map(lambda job: _score_filing(model, job[0], job[1], client, cache_dir), jobs):
                if scored is None:
                    result.not_run += 1
                else:
                    result.scored += scored
    except DecisionError as exc:
        return ModelResult(model, failed=True, error=str(exc))
    return result


def metrics(result: ModelResult, cutoff: Optional[float] = None) -> dict:
    scored = result.scored
    cutoff = cutoff_for(scored) if cutoff is None else cutoff
    return {
        "model": result.model, "cutoff": cutoff, "examples": len(scored), "filings_not_run": result.not_run,
        "right": sum(s.right for s in scored), "wrong": sum(not s.right for s in scored),
        "wrong_flagged": flagged_share(scored, cutoff, right=False),
        "real_mistakes_flagged": flagged_share(scored, cutoff, right=False, kinds=REAL_MISTAKES),
        "real_mistakes": sum(s.kind in REAL_MISTAKES for s in scored),
        "neighbours_flagged": flagged_share(scored, cutoff, right=False, kinds=("neighbour",)),
        "right_flagged": flagged_share(scored, cutoff, right=True),
        "auroc": auroc(scored), "bins": bins(scored),
    }


def _pct(value: Optional[float]) -> str:
    return "-" if value is None else f"{100 * value:.1f}%"


def print_report(rows: List[dict], failed: List[ModelResult]) -> None:
    print(f"{'model':32} {'cut-off':>8} {'wrong flagged':>14} {'real flagged':>13} {'right flagged':>14} "
          f"{'AUROC':>6} {'not run':>8}")
    for m in rows:
        real = f"{_pct(m['real_mistakes_flagged'])} of {m['real_mistakes']}"
        print(f"{m['model']:32} {m['cutoff']:>8.4f} {_pct(m['wrong_flagged']):>14} {real:>13} "
              f"{_pct(m['right_flagged']):>14} {m['auroc'] or 0:>6.3f} {m['filings_not_run']:>8}")
    for r in failed:
        print(f"{r.model:32} FAILED: {r.error}")
    for m in rows:
        print(f"\n{m['model']}: {m['examples']} examples ({m['right']} right, {m['wrong']} wrong); predicted vs actual")
        for row in m["bins"]:
            print(f"  {row['bin']}  n={row['count']:>5}  predicted {_pct(row['predicted']):>7}  "
                  f"actual right {_pct(row['actual']):>7}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(CANDIDATE_MODELS))
    parser.add_argument("--dev", action="store_true", help="Score the dev set (default: eval).")
    parser.add_argument("--cutoff", type=float, help="Use this cut-off instead of setting one (for dev).")
    parser.add_argument("--save", action="store_true", help="Write the first model's metrics to confidence.json.")
    args = parser.parse_args()

    which = "dev" if args.dev else "eval"
    examples, skipped = build_set(which)
    trees = {f: tree for f in sorted({(e.ticker, e.fiscal_year) for e in examples})
             if (tree := load_tree(*f)) is not None}
    print(f"{which}: {len(trees)} filings, {len(examples)} examples ({dict(Counter(e.kind for e in examples))})")

    rows, failed = [], []
    for model in args.models:
        result = score_model(model, trees, examples, cache_dir=CACHE_DIR)
        (failed.append(result) if result.failed else rows.append(metrics(result, args.cutoff)))
    print_report(rows, failed)
    if args.save and rows:
        SAVED.write_text(json.dumps({"set": which, **rows[0]}, indent=2) + "\n", encoding="utf-8")
        print(f"\nsaved {SAVED.name}")


if __name__ == "__main__":
    main()
