"""Keeps a valuation input the judge read only when its number is really in the user's message.

The judge says which input changes and how; the number and its unit are read from the message by code, so a value the
model made up never reaches the valuation. What it cannot catch is the wrong one of two numbers in the message.
"""

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

from app.agents.specialized.supervisor.modules.query_intent import InputChange
from app.agents.specialized.supervisor.modules.valuation_parameters.schema import OVERRIDE_FIELDS, InputReading, Step
from app.agents.specialized.supervisor.modules.valuation_parameters.thresholds import MAX_RATE_STEP

RATES = ("wacc", "terminal_growth")
SOME_INPUT = "valuation input"  # the user set something, and not even which input is clear

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_WORDS: Dict[str, float] = {word: float(n) for n, word in enumerate(_ONES)}
_WORDS.update({word: float(n * 10) for n, word in enumerate("twenty thirty forty fifty".split(), start=2)}, hundred=100.0)
_WORD = "|".join(sorted(_WORDS, key=len, reverse=True))
_UNIT = (r"(?:\s*(?P<unit>%|percent(?:age\s+points?)?\b|per\s+cent\b|pct\b|bps\b|basis\s+points?\b|points?\b|pts?\b|pp\b)"
         r"|[\s-]*(?P<other>years?\b|yrs?\b|months?\b|quarters?\b|x\b|times\b))?")
_DIGITS = re.compile(rf"(?P<dollar>\$\s*)?(?<![\w.,])(?P<digits>-?(?:\d[\d,]*(?:\.\d+)?|\.\d+)){_UNIT}", re.IGNORECASE)
_SPELLED = re.compile(
    rf"\b(?P<whole>{_WORD})(?:[\s-](?P<ones>{'|'.join(_ONES[1:10])}))?"
    rf"(?:\s+point\s+(?P<tenths>{'|'.join(_ONES[:10])})\b|\s+and\s+a\s+(?P<part>half|quarter))?\b{_UNIT}", re.IGNORECASE)
_PART = re.compile(rf"\b(?P<part>half|quarter)(?:\s+(?:of\s+)?an?)?{_UNIT}", re.IGNORECASE)
_ARTICLE = re.compile(rf"\ban?{_UNIT}", re.IGNORECASE)
_PARTS = {"half": 0.5, "quarter": 0.25}

MAX_ANSWER_WORDS = 6  # a longer reply to our question is a request of its own
_AMOUNT_OF_CHANGE = re.compile(rf"\b(?:points?(?!\s+(?:{'|'.join(_ONES[:10])})\b)|pts?|pp|bps|basis)\b")
_ANSWER_WORDS = frozenset("a about around at beta discount go growth i is it let lets make of ok okay please price rate s say "
                          "set share take terminal the to try use wacc with yes".split())


@dataclass(frozen=True)
class _Number:
    """One number of the message. `unit`: "%" (percent or points), "bps", "$" or "" for none."""

    amount: float
    unit: str


def read_input_changes(changes: Sequence[InputChange], message: str, sets_input: bool) -> InputReading:
    """`sets_input`: the judge says the user sets an input, so finding none means we missed it."""
    numbers = numbers_in(message)
    values: Dict[str, float] = {}
    steps: Dict[str, Step] = {}
    cleared: Set[str] = set()
    unread: List[str] = []
    for change in changes:
        name = change.input
        if change.action == "clear":
            cleared.update(OVERRIDE_FIELDS if name == "all" else (name,))
            continue
        if name == "all":
            unread.append(SOME_INPUT)
            continue
        found = _find(change.number, numbers)
        value = _value(name, found) if change.action == "set" else None
        step = _step(name, found, change.action) if change.action != "set" else None
        if name in steps or (name in values and value != values[name]) or (value is None and step is None):
            unread.append(name)  # two different values for one input, or none we can confirm
        elif value is not None:
            values[name] = value
        else:
            steps[name] = step
    unread += [name for name in steps if name in values]  # "set it to 9%" and "raise it by 1" at once
    if sets_input and not changes:
        unread.append(SOME_INPUT)
    lost = set(unread)
    return InputReading(
        values={name: value for name, value in values.items() if name not in lost},
        steps={name: step for name, step in steps.items() if name not in lost},
        cleared=frozenset(cleared), unread=tuple(dict.fromkeys(unread)))


def changes_in_answer(
    asked: Sequence[str], changes: Sequence[InputChange], message: str,
) -> Optional[List[InputChange]]:
    """The changes in a short reply to our question about the `asked` inputs; None when it is about something else.

    A bare number ("10%", "let's say 10") is the new value of the one input we asked about, whatever the judge made of
    it: after "a higher WACC" it may read "10%" as an amount to add."""
    if len(message.split()) > MAX_ANSWER_WORDS or "?" in message:
        return None
    rest = _SPELLED.sub(" ", _DIGITS.sub(" ", message.lower()))
    bare = len(numbers_in(message)) == 1 and not _AMOUNT_OF_CHANGE.search(message.lower()) \
        and set(re.findall(r"[a-z]+", rest)) <= _ANSWER_WORDS
    if bare and len(asked) == 1 and asked[0] in OVERRIDE_FIELDS and {change.input for change in changes} <= {asked[0]}:
        return [InputChange(input=asked[0], action="set", number=message)]
    return list(changes) or None


def numbers_in(message: str) -> List[_Number]:
    """Every number of the message in digits or words, without spans of time and multiples ("5 years", "12x")."""
    text = (message or "").lower()
    found: List[_Number] = []
    for match in _DIGITS.finditer(text):
        if match["other"] is None:
            amount = float(match["digits"].replace(",", ""))
            found.append(_Number(amount, "$" if match["dollar"] else _unit(match["unit"])))
    for match in _SPELLED.finditer(text):
        if match["other"] is None:
            amount = _WORDS[match["whole"]] + _WORDS.get(match["ones"], 0.0)
            amount += _WORDS.get(match["tenths"], 0.0) / 10 + _PARTS.get(match["part"], 0.0)
            found.append(_Number(amount, _unit(match["unit"])))
    text = _SPELLED.sub(" ", text)  # so "nine and a half percent" is not also read as half a percent
    found += [_Number(_PARTS[match["part"]], _unit(match["unit"])) for match in _PART.finditer(text) if match["unit"]]
    text = _PART.sub(" ", text)
    found += [_Number(1.0, _unit(match["unit"])) for match in _ARTICLE.finditer(text) if match["unit"]]
    return found


def _unit(raw: Optional[str]) -> str:
    if raw is None:
        return ""
    return "bps" if raw.startswith(("bps", "basis")) else "%"


def _find(number: Optional[str], numbers: Sequence[_Number]) -> Optional[_Number]:
    """The message's own number for the one the judge names; 0.09 and 9% are the same number."""
    named = numbers_in(number or "")
    if len(named) != 1:
        return None
    amount = named[0].amount
    same = [n for n in numbers if math.isclose(n.amount, amount)]
    same = same or [n for n in numbers if n.unit == "%" and math.isclose(n.amount / 100, amount)]
    same = same or [n for n in numbers if not n.unit and named[0].unit == "%" and math.isclose(n.amount * 100, amount)]
    return max(same, key=lambda n: bool(n.unit), default=None)


def _value(name: str, number: Optional[_Number]) -> Optional[float]:
    if number is None:
        return None
    if name in RATES:
        if number.unit == "$":
            return None
        if number.unit == "bps":
            return number.amount / 10_000
        return number.amount / 100 if number.unit == "%" or abs(number.amount) >= 1 else number.amount
    if number.unit in ("%", "bps") or (name == "beta" and number.unit == "$"):
        return None
    if name == "share_price" and (number.amount <= 0 or (not number.unit and _is_a_year(number.amount))):
        return None
    return number.amount


def _step(name: str, number: Optional[_Number], action: str) -> Optional[Step]:
    """Rates move by points. A step too large for that is more likely a share of the rate, so it is not read."""
    if number is None or number.amount <= 0:
        return None
    sign = 1 if action == "raise" else -1
    if name in RATES:
        if number.unit == "$":
            return None
        per = 10_000 if number.unit == "bps" else 100 if number.unit == "%" or number.amount >= 0.1 else 1
        amount = number.amount / per
        return Step(sign * amount) if amount <= MAX_RATE_STEP else None
    if number.unit == "bps" or (name == "beta" and number.unit == "$"):
        return None
    return Step(sign * number.amount / 100, relative=True) if number.unit == "%" else Step(sign * number.amount)


def _is_a_year(amount: float) -> bool:
    return amount.is_integer() and 1900 <= amount <= 2100
