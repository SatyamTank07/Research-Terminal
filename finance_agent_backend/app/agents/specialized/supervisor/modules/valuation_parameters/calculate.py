"""Applies the message's input changes to the ones the session remembers, and checks what comes out.

The record lives in `session_state["valuation_overrides"]`, bound to the ticker it was applied to. A value given before
a company is named ("Run a DCF at 8% WACC" -> "Apple") is stored unbound and attaches to the next research ticker.
Switching to a different company drops it. An implausible value is refused with a warning and never reaches the DCF.
"""

from typing import Any, Dict, List, Mapping, Optional

from app.agents.specialized.supervisor.modules.valuation_parameters.schema import (
    OVERRIDE_FIELDS,
    InputReading,
    ValuationParameters,
)
from app.agents.specialized.supervisor.modules.valuation_parameters.thresholds import (
    BETA_BAND,
    DEFAULT_TERMINAL_GROWTH,
    TERMINAL_GROWTH_BAND,
    WACC_BAND,
)

LABELS = {"wacc": "discount rate", "terminal_growth": "terminal growth", "beta": "beta", "share_price": "share price"}
_BANDS = {"wacc": WACC_BAND, "terminal_growth": TERMINAL_GROWTH_BAND, "beta": BETA_BAND}
_FORMATS = {"wacc": "{:.2%}", "terminal_growth": "{:.2%}", "beta": "{:.2f}", "share_price": "${:,.2f}"}


def resolve_valuation_parameters(
    reading: InputReading, stored: Optional[Mapping[str, Any]], ticker: Optional[str]
) -> ValuationParameters:
    """This turn's inputs on top of the ones remembered for the ticker; a clear goes first, so "drop my WACC, use 8%"
    ends at 8%."""
    ticker = (ticker or "").upper() or None
    carried = {name: value for name, value in _remembered(stored, ticker).items() if name not in reading.cleared}
    unread = list(reading.unread)
    changed = dict(reading.values)
    for name, step in reading.steps.items():
        if name in carried:
            earlier = carried[name]
            changed[name] = round(earlier * (1 + step.amount) if step.relative else earlier + step.amount, 10)
        else:
            unread.append(name)  # the value it moves from is one we worked out, not one the user set

    notes: List[str] = []
    values = dict(carried)
    for name in [name for name in OVERRIDE_FIELDS if name in changed]:
        problem = _problem(name, changed[name])
        if problem:
            notes.append(_refusal(name, changed.pop(name), problem, carried.get(name)))
        else:
            values[name] = changed[name]
    growth, wacc = values.get("terminal_growth"), values.get("wacc")
    if growth is not None and wacc is not None and growth >= wacc:
        notes.append(_refusal("terminal_growth", values.pop("terminal_growth"),
                              f"it must be below the {wacc:.2%} discount rate", None))

    unread = list(dict.fromkeys(unread))
    if unread:
        notes.append(f"Ignored the change to {', '.join(LABELS.get(name, name) for name in unread)}: its value could not be read.")
    kept = sorted(name for name in values if name not in changed)
    return ValuationParameters(
        overrides={"ticker": ticker, **values} if values else {},
        notes=tuple(notes),
        carry_note=f"Applied {', '.join(kept)} specified earlier in the conversation." if kept else None,
        unread=tuple(unread),
    )


def _remembered(stored: Optional[Mapping[str, Any]], ticker: Optional[str]) -> Dict[str, float]:
    """Values given before a company was named, or bound to this one."""
    bound_to = ((stored or {}).get("ticker") or "").upper() or None
    if not stored or bound_to not in (None, ticker):
        return {}
    return {name: stored[name] for name in OVERRIDE_FIELDS if stored.get(name) is not None}


def _problem(name: str, value: float) -> Optional[str]:
    if name in _BANDS:
        low, high = _BANDS[name]
        shown = _FORMATS[name]
        return None if low <= value <= high else f"outside the plausible range {shown.format(low)}–{shown.format(high)}"
    return None if value > 0 else "it must be above zero"


def _refusal(name: str, value: float, problem: str, earlier: Optional[float]) -> str:
    shown = _FORMATS[name]
    used = "the model default was used" if earlier is None else f"your earlier {shown.format(earlier)} stays"
    return f"Ignored {LABELS[name]} {shown.format(value)}: {problem}; {used}."


def resolve_terminal_growth(overrides: Mapping[str, Any]) -> float:
    """User-specified perpetual growth (already range-checked), else the house default."""
    value = overrides.get("terminal_growth")
    return float(value) if value is not None else DEFAULT_TERMINAL_GROWTH
