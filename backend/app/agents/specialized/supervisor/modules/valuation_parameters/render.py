"""The question the desk asks when the user changed an input and the new value could not be read."""

from typing import Sequence

from app.agents.specialized.supervisor.modules.valuation_parameters.thresholds import (
    BETA_BAND,
    TERMINAL_GROWTH_BAND,
    WACC_BAND,
)
from app.agents.specialized.supervisor.modules.valuation_parameters.verify import SOME_INPUT

ASK_WHICH_INPUT = (
    "Which valuation input should I change, and to what number? You can set the WACC, terminal growth, beta or share price."
)
NOTHING_RUN = "I have not run anything yet."
_ASKED = {
    "wacc": ("WACC", "between {:.0%} and {:.0%}".format(*WACC_BAND)),
    "terminal_growth": ("terminal growth", "between {:.0%} and {:.0%}".format(*TERMINAL_GROWTH_BAND)),
    "beta": ("beta", "between {} and {:.0f}".format(*BETA_BAND)),
    "share_price": ("share price", "in dollars"),
}


def input_question(unread: Sequence[str]) -> str:
    """Asks for a number, because "a higher WACC" can mean any."""
    if SOME_INPUT in unread:
        return f"{ASK_WHICH_INPUT} {NOTHING_RUN}"
    names = " and ".join(_ASKED[name][0] for name in unread)
    ranges = "; ".join(f"{_ASKED[name][0]} {_ASKED[name][1]}" for name in unread) if len(unread) > 1 else _ASKED[unread[0]][1]
    return f"What {names} should I use? Please give a number ({ranges}). {NOTHING_RUN}"
