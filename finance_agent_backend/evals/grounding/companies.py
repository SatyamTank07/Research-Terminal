"""The companies the grounding baseline runs on: five we know and five nobody opened while the prompts were written."""

import random
from typing import Iterable, List, Set

SEED = 20261224
UNSEEN = 5
KNOWN = ("AMZN", "NVDA", "KO", "LOW", "Q")
# Reports or answers of these were read while prompts were written (or shaped a rule), so they cannot count as unseen.
OPENED = {"AAPL", "TSLA", "PFE", "PSTG", "WSM", "MCD"}


def draw_unseen(ingested: Iterable[str], excluded: Set[str], seed: int = SEED) -> List[str]:
    """Every company that may stand as unseen, in a fixed random order: the first ones are used, the next ones replace a
    company whose report could not be completed."""
    pool = sorted(set(ingested) - excluded)
    random.Random(seed).shuffle(pool)
    return pool


def unseen_companies() -> List[str]:
    from app.database import SessionLocal
    from app.models import ANNUAL_REPORT_FILING_TYPE, Document
    from evals.ingestion.sample import scope_tickers

    with SessionLocal() as db:
        rows = db.query(Document.ticker).filter(Document.filing_type == ANNUAL_REPORT_FILING_TYPE).distinct().all()
    tuned_on = scope_tickers("eval") | scope_tickers("dev") | scope_tickers("holdout")
    return draw_unseen((row[0] for row in rows), tuned_on | OPENED | set(KNOWN))
