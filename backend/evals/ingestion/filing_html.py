"""The original 10-K HTML of a stored filing: the answer key for what ingestion should have stored.

Filings ingested by `evals.ingest_eval_set` are already saved under `data/sec_filings/<TICKER>/`; any other stored
filing is downloaded there once from the SEC archive (the accession comes from the SEC filing index).
"""

from pathlib import Path
from typing import Optional

from evals.ingest_eval_set import FILINGS_DIR, Filing, download
from evals.ingestion.sec_index import IndexedFiling
from evals.ingestion.stored import StoredFiling


def filing_html(stored: StoredFiling, sec: Optional[IndexedFiling], company_cik: int, user_agent: Optional[str]) -> Optional[Path]:
    """The saved HTML of the stored filing, downloaded first when missing; None when it is neither saved nor findable."""
    path = FILINGS_DIR / stored.ticker / stored.source_filename
    if path.exists():
        return path
    if sec is None:
        return None
    if not user_agent:
        raise SystemExit('Set SEC_USER_AGENT, e.g. "Your Name you@example.com", to download the missing filing HTML.')
    return download(Filing(stored.ticker, company_cik, sec.accession, sec.document, sec.period_end), user_agent)
