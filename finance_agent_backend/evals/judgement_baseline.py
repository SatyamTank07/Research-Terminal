"""What a baseline of a judgement eval keeps, and how a later run is held against it.

A baseline names every graded thing with its outcome, not only the totals: a run that finds one item and loses another
has the same totals and is not the same result. A filing whose result is incomplete or not today's is neither saved nor
compared. Model replies vary, so one changed item after a new paid run can be chance.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

BASELINES = Path(__file__).resolve().parent / "baselines"
BETTER, WORSE, CHANGED = "BETTER", "WORSE", "CHANGED"
NOT_SCORING = frozenset(("user_checked", "reason", "quotes", "covers", "debatable_why", "notes"))  # label fields no score reads


@dataclass(frozen=True)
class Graded:
    """The outcome of one named thing."""

    outcome: str
    good: Optional[bool]  # None: not scored
    error: Optional[float] = None  # for a measured thing, how far off it is; it then decides what is better


@dataclass
class Judged:
    """One run of a judgement eval."""

    model: str
    answer_key: str
    scores: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # name -> count, out of
    filings: Dict[str, Dict[str, Graded]] = field(default_factory=dict)
    blocked: Dict[str, str] = field(default_factory=dict)  # filing -> why it can be neither saved nor compared
    doubts: List[str] = field(default_factory=list)  # other reasons not to save


def key_version(labels: Path) -> str:
    """Changes when a label changes in a way that can move a score."""
    def scoring(value: Any) -> Any:
        if isinstance(value, dict):
            return {name: scoring(held) for name, held in value.items() if name not in NOT_SCORING}
        return [scoring(held) for held in value] if isinstance(value, list) else value
    text = json.dumps(scoring(json.loads(labels.read_text(encoding="utf-8"))), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def by_name(graded: Iterable[Tuple[str, Graded]]) -> Dict[str, Graded]:
    """Numbers a name that comes back, so that none is lost."""
    found: Dict[str, Graded] = {}
    for name, one in graded:
        unique, n = name, 1
        while unique in found:
            n += 1
            unique = f"{name} ({n})"
        found[unique] = one
    return found


def finish(judged: Judged, path: Path, save: bool) -> int:
    """Prints the run against the baseline and saves it when asked; the exit code is 1 when it could not be saved."""
    if path.exists():
        print("\n".join(["\nAgainst the baseline", *(f"  {line}" for line in compare(judged, read(path)))]))
    if not save:
        return 0
    against = [*(f"{name}: {why}" for name, why in judged.blocked.items()), *judged.doubts]
    if against or not judged.filings:
        print("\n".join(["\nBaseline NOT saved:", *(f"  {why}" for why in against or ["nothing was scored"])]))
        return 1
    path.write_text(json.dumps(to_json(judged), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nBaseline saved: {path.name}")
    return 0


def to_json(judged: Judged) -> Dict[str, Any]:
    def entry(one: Graded) -> Dict[str, Any]:
        return {"outcome": one.outcome, "good": one.good, **({} if one.error is None else {"error": one.error})}
    return {
        "model": judged.model, "answer_key": judged.answer_key,
        "scores": {name: {"count": count, "of": of} for name, (count, of) in judged.scores.items()},
        "filings": {filing: {name: entry(one) for name, one in graded.items()} for filing, graded in judged.filings.items()},
    }


def read(path: Path) -> Judged:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return Judged(raw["model"], raw["answer_key"],
                  {name: (score["count"], score["of"]) for name, score in raw["scores"].items()},
                  {filing: {name: Graded(**one) for name, one in graded.items()} for filing, graded in raw["filings"].items()})


def compare(now: Judged, before: Judged) -> List[str]:
    notes = []
    if now.answer_key != before.answer_key:
        notes.append("THE ANSWER KEY CHANGED since the baseline: a change below can come from the labels, not from the agent")
    if now.model != before.model:
        notes.append(f"another model: {before.model} -> {now.model}")
    notes += [f"{name}: not compared, {why}" for name, why in now.blocked.items()]
    notes += [f"{name}: not in the baseline" for name in now.filings if name not in before.filings]

    steps = [step for filing, graded in now.filings.items() if filing in before.filings
             for step in _steps(filing, graded, before.filings[filing])]
    if now.filings.keys() == before.filings.keys() and not now.blocked:  # a blocked filing may still be in the totals
        steps += [f"{name}: {_share(before.scores.get(name))} -> {_share(now.scores.get(name))}"
                  for name in dict.fromkeys((*before.scores, *now.scores)) if before.scores.get(name) != now.scores.get(name)]
    compared = any(filing in before.filings for filing in now.filings)
    return notes + (steps or (["no change"] if compared else []))


def _steps(filing: str, now: Mapping[str, Graded], before: Mapping[str, Graded]) -> List[str]:
    found = []
    for name in dict.fromkeys((*before, *now)):
        old, new = before.get(name), now.get(name)
        if old != new:
            told = f"{old.outcome if old else 'not there'} -> {new.outcome if new else 'not there'}"
            found.append(f"{_direction(old, new)} {filing}, {name}: {told}")
    return sorted(found, key=lambda line: (WORSE, BETTER, CHANGED).index(line.split(" ", 1)[0]))


def _direction(old: Optional[Graded], new: Optional[Graded]) -> str:
    if old and new and old.error is not None and new.error is not None:
        return CHANGED if old.error == new.error else BETTER if new.error < old.error else WORSE
    was, is_now = (one.good if one else None for one in (old, new))
    if old is None or new is None:  # a wrong item that is gone is an improvement, a right one a loss
        good = is_now if old is None else None if was is None else not was
        return CHANGED if good is None else BETTER if good else WORSE
    if was == is_now or None in (was, is_now):
        return CHANGED
    return BETTER if is_now else WORSE


def _share(score: Optional[Tuple[int, int]]) -> str:
    return "not scored" if score is None else f"{score[0]} of {score[1]}"
