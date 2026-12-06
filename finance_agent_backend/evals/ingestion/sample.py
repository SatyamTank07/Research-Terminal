"""The fixed sample each ingestion fix is measured on before the full run: one stored 10-K per eval company.

Re-ingesting all 47 filings after every change is slow, so each fix re-ingests these 15 and scores them; the full
re-ingest closes the work. Each one is the company's year with the most Layer 0 failures in the baseline of
2026-12-03, so every fix has filings it should move; WMT 2025 was clean and is the control. The list stays the same
for the whole fix series so each diff compares like with like.
"""

from typing import Iterable, List, Tuple

from evals.ingestion.stored import StoredFiling

SAMPLE: Tuple[Tuple[str, int], ...] = (
    ("AAPL", 2026),
    ("ADBE", 2025),
    ("AMD", 2024),
    ("AMZN", 2025),
    ("CAT", 2025),
    ("CVX", 2025),
    ("HON", 2025),
    ("JNJ", 2025),
    ("KO", 2025),
    ("MSFT", 2024),
    ("NVDA", 2025),
    ("PFE", 2025),
    ("PG", 2025),
    ("TSLA", 2025),
    ("WMT", 2025),
)


def in_sample(filings: Iterable[StoredFiling]) -> List[StoredFiling]:
    """The sample filings among `filings`, in their given order."""
    wanted = set(SAMPLE)
    return [f for f in filings if (f.ticker, f.fiscal_year) in wanted]
