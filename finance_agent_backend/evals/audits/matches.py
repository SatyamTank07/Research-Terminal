"""Which labels an item reported by the Auditor belongs to, kept in git.

Code matches an item by itself when exactly one label of the same year has both the same amount and a telling word in
common with it. Every other item needs a reader, who decides by what happened, never by shared words. An item can hold
several events (one table row often does) or a part of one. A match is tied to the item's year, label and amount, word for
word: when the model writes one differently, the scorer asks for a new match.

The reader also searches the tables the model was given for rows that hold a one-off inside a larger amount made up of
labelled events only. Where these are all one-offs, proposing the row would have been right. A search counts only for the
very tables it was done on.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from evals.audits.labels import FilingLabels, OneOffLabel

MATCHES = Path(__file__).resolve().parent / "matches.json"
SAME_AMOUNT = 0.005  # of the label's amount, for a match by code
ItemKey = Tuple[int, str, float]
# Words that name a kind of line, not an event.
PLAIN_WORDS = frozenset(
    "and the for from with before after other net total income loss losses gain gains charge charges cost costs expense "
    "expenses amount item items related year years company companies assets".split())


@dataclass(frozen=True)
class Held:
    label: str
    amount: Optional[float] = None  # the part of the event that is held; None: all of it


@dataclass(frozen=True)
class Match:
    fiscal_year: int
    item: str
    amount: float
    holds: Tuple[Held, ...]  # empty: no label fits
    reason: str
    user_checked: bool
    unsure: Optional[str] = None
    could_hold: Tuple[str, ...] = ()  # labels that an unsure match may hold instead
    by_code: bool = False

    @property
    def key(self) -> ItemKey:
        return self.fiscal_year, self.item, self.amount


@dataclass(frozen=True)
class Row:
    """A table row the model was given, whose whole amount is made of labelled events."""

    fiscal_year: int
    chunk_id: str
    row: str
    amount: float
    holds: Tuple[Held, ...]
    reason: str
    user_checked: bool
    unsure: Optional[str] = None


@dataclass(frozen=True)
class FilingMatches:
    items: Mapping[ItemKey, Match]
    rows: Tuple[Row, ...] = ()
    searched_tables: Optional[str] = None  # the fingerprint of the tables that a reader searched for `rows`


NO_MATCHES = FilingMatches({})


def fingerprint(pool: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(pool.items())).encode("utf-8")).hexdigest()


def load_matches(filings: Sequence[FilingLabels], path: Path = MATCHES) -> Dict[str, FilingMatches]:
    """The matches of each labelled filing, by its name."""
    read = {filing.name: NO_MATCHES for filing in filings}
    if not path.exists():
        return read
    keys = {filing.name: filing for filing in filings}
    for raw in json.loads(path.read_text(encoding="utf-8")):
        name = f"{raw['ticker']} FY{raw['fiscal_year']}"
        if name not in keys:
            raise ValueError(f"{path.name}: {name} has no labels")
        read[name] = _read(keys[name], raw)
    return read


def _read(filing: FilingLabels, raw: Dict[str, Any]) -> FilingMatches:
    items: Dict[ItemKey, Match] = {}
    for entry in raw["items"]:
        match = Match(**{**entry, "holds": _holds(entry), "could_hold": tuple(entry.get("could_hold", ()))})
        names = [held.label for held in match.holds] + list(match.could_hold)
        problem = "matched twice" if match.key in items else _problem(match, match.item, names, filing)
        if problem:
            raise ValueError(f"{filing.name}, '{match.item}': {problem}")
        items[match.key] = match
    rows = tuple(Row(**{**entry, "holds": _holds(entry)}) for entry in raw.get("rows", ()))
    for row in rows:
        problem = _problem(row, row.row, [held.label for held in row.holds], filing)
        if not problem and (not row.holds or not same(abs(signed_sum(row.holds, row.fiscal_year, filing)), row.amount, 0.01)):
            problem = "the events do not add up to the row"
        if problem:
            raise ValueError(f"{filing.name}, '{row.row}': {problem}")
    return FilingMatches(items, rows, raw.get("searched_tables"))


def _holds(entry: Dict[str, Any]) -> Tuple[Held, ...]:
    return tuple(Held(**held) for held in entry["holds"])


def _problem(entry: Any, text: str, names: Sequence[str], filing: FilingLabels) -> Optional[str]:
    for name in names:
        label = filing.one_off(entry.fiscal_year, name)
        if label is None:
            return f"there is no label '{name}' in FY{entry.fiscal_year}"
        for held in entry.holds:
            if held.label == name and held.amount is not None and not 0 < held.amount <= label.amount:
                return f"holds more of '{name}' than there is"
    held_labels = [filing.one_off(entry.fiscal_year, held.label) for held in entry.holds]
    if len({label.key for label in held_labels}) < len(held_labels) or \
            any(whole in held_labels for label in held_labels for whole in filing.wholes(label)):
        return "holds one event twice"
    if not (text.strip() and entry.reason.strip()):
        return "needs a text and a reason"
    if not isinstance(entry.user_checked, bool):
        return "user_checked is true or false"
    return None


def same(one: float, other: float, tolerance: float) -> bool:
    return abs(one - other) <= tolerance * max(abs(one), abs(other))


def signed_sum(holds: Sequence[Held], fiscal_year: int, filing: FilingLabels) -> float:
    """What the held events added to reported earnings."""
    total = 0.0
    for held in holds:
        label = filing.one_off(fiscal_year, held.label)
        total += label.signed if held.amount is None else held.amount * (1 if label.signed > 0 else -1)
    return total


def item_key(item: NormalizationAdjustment) -> ItemKey:
    return item.fiscal_year, item.label, item.amount


def match_of(item: NormalizationAdjustment, filing: FilingLabels, matches: FilingMatches) -> Optional[Match]:
    """The reader's match, else the one that code can decide; None when a reader has to."""
    return matches.items.get(item_key(item)) or _by_code(item, filing)


def _by_code(item: NormalizationAdjustment, filing: FilingLabels) -> Optional[Match]:
    close = [label for label in filing.one_offs
             if label.fiscal_year == item.fiscal_year and same(label.amount, item.amount, SAME_AMOUNT)
             and _words(item.label) & _label_words(label)]
    if len(close) != 1:
        return None
    return Match(*item_key(item), (Held(close[0].name),), "same year and amount, and a shared word",
                 user_checked=False, by_code=True)


def _label_words(label: OneOffLabel) -> frozenset:
    return _words(f"{label.name} {label.covers}")


def _words(text: str) -> frozenset:
    return frozenset(re.findall(r"[a-z]{3,}", text.lower())) - PLAIN_WORDS


def unmatched(items: Sequence[NormalizationAdjustment], filing: FilingLabels,
              matches: FilingMatches) -> List[NormalizationAdjustment]:
    return [item for item in items if match_of(item, filing, matches) is None]
