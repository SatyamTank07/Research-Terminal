"""The fixed sample each ingestion fix is measured on before the full run: one stored 10-K per eval company.

Re-ingesting all 47 filings after every change is slow, so each fix re-ingests these 15 and scores them; the full
re-ingest closes the work. Each one is the company's year with the most Layer 0 failures in the baseline of
2026-12-03, so every fix has filings it should move; WMT 2025 was clean and is the control. The list stays the same
for the whole fix series so each diff compares like with like.

It also says which companies a scorecard run covers: the eval set by default, the dev set or the holdout on request.
"""

from typing import Iterable, List, Set, Tuple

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


def scope_tickers(scope: str = "eval") -> Set[str]:
    """The companies a scorecard run covers: "eval" (the eval set), "dev" (`--dev`) or "holdout" (`--holdout`)."""
    from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT  # ingest_eval_set imports this module

    return set({"eval": EVAL_SET, "dev": DEV_SET, "holdout": HOLDOUT}[scope])


def run_scope(dev: bool, holdout: bool) -> str:
    """The scope the `--dev` / `--holdout` flags of a scorecard run name; both at once is refused."""
    if dev and holdout:
        raise SystemExit("--dev and --holdout are separate sets: pick one.")
    return "dev" if dev else "holdout" if holdout else "eval"


def in_scope(filings: Iterable[StoredFiling], scope: str = "eval") -> List[StoredFiling]:
    """The filings of the companies a scorecard run covers, in their given order."""
    tickers = scope_tickers(scope)
    return [f for f in filings if f.ticker in tickers]
