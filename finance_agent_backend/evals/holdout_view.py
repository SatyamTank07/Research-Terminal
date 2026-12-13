"""What a scorecard run may print about the holdout: aggregate scores only, unless `--show-holdout-details` asks for
details, after which the holdout is no longer clean. Shared by the ingestion and extraction scorecards and `run.py`."""

from typing import Optional

from evals.ingestion.sample import scope_tickers

HOLDOUT_HIDDEN = "Holdout details hidden: only the aggregate scores are shown (--show-holdout-details prints them)."
HOLDOUT_UNCLEAN = "WARNING: the holdout is no longer clean after this run: its details are printed."


def covers_holdout(scope: str, ticker: Optional[str]) -> bool:
    """True when the run covers a holdout company: a `--holdout` run, or a `--ticker` that names one."""
    return scope == "holdout" or (ticker is not None and ticker.upper() in scope_tickers("holdout"))


def hides_details(scope: str, ticker: Optional[str], show_holdout_details: bool) -> bool:
    """A run that covers the holdout prints aggregate scores only, unless `--show-holdout-details` asks for details."""
    return covers_holdout(scope, ticker) and not show_holdout_details


def holdout_ticker_error(ticker: Optional[str], show_holdout_details: bool) -> Optional[str]:
    """Why a `--ticker` naming a holdout company is refused, or None when the run may go ahead."""
    if ticker and ticker.upper() in scope_tickers("holdout") and not show_holdout_details:
        return (f"{ticker.upper()} is a holdout company: its details stay hidden. Pass --show-holdout-details to print "
                "them (the holdout is no longer clean after that run).")
    return None


def holdout_warning(scope: str, ticker: Optional[str], show_holdout_details: bool) -> Optional[str]:
    """The warning a run prints when it shows holdout details."""
    return HOLDOUT_UNCLEAN if show_holdout_details and covers_holdout(scope, ticker) else None
