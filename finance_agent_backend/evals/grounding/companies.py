"""The companies the grounding baseline runs on: five we know and five nobody opened while the prompts were written."""

from typing import List

UNSEEN = 5
KNOWN = ("AMZN", "NVDA", "KO", "LOW", "Q")
# Reports or answers of these were read while prompts were written (or shaped a rule), so they cannot count as unseen.
OPENED = {"AAPL", "TSLA", "PFE", "PSTG", "WSM", "MCD"}

# Drawn once at random (seed 20261224) from the ingested companies that no eval set, prompt or rule was built on, and
# fixed here: ingesting another company must not change which ones are unseen. The first ones are used; the next ones
# replace a company whose report could not be completed.
DRAWN = ("TPL", "RDDT", "PHM", "BMY", "OXY", "DDOG", "CASY", "BIIB", "CPRT", "IBM", "MPWR", "GPC", "PLTR", "PSX", "DECK", "CMG")


def unseen_companies() -> List[str]:
    return list(DRAWN)
