"""The company CIK the SEC answer keys are read under: the one the stored filing declares, else the ticker's.

A ticker can move to a new company: in July 2026 "XOM" passed to ExxonMobil Holdings Corp (a new parent with no 10-K
yet), while every Exxon Mobil 10-K stays under the old registrant's CIK. Each 10-K tags its own registrant
(dei:EntityCentralIndexKey), so the answer keys (the SEC filing index, the company facts) are read under that CIK;
the ticker list is only the fallback for a company with no stored, tagged filing.
"""

import re
from pathlib import Path
from typing import Optional

from evals.extraction.sec_xbrl import cik
from evals.ingest_eval_set import FILINGS_DIR
from evals.ingestion.stored import stored_10ks

_DECLARED_CIK = re.compile(r'name="dei:EntityCentralIndexKey"[^>]*>\s*(\d{1,10})\s*<', re.IGNORECASE)
HEAD_CHARS = 1_000_000  # the dei facts sit in the iXBRL header at the top of the file


def declared_cik(html: Path) -> Optional[int]:
    """The registrant CIK the filing tags itself with; None when the file is missing or untagged."""
    if not html.exists():
        return None
    match = _DECLARED_CIK.search(html.read_text(encoding="utf-8", errors="ignore")[:HEAD_CHARS])
    return int(match.group(1)) if match else None


def company_cik(ticker: str, user_agent: Optional[str], refresh: bool) -> int:
    """The CIK declared by the company's newest stored 10-K, else the one the SEC ticker list gives."""
    for filing in sorted(stored_10ks(ticker), key=lambda f: f.fiscal_year, reverse=True):
        declared = declared_cik(FILINGS_DIR / filing.ticker / filing.source_filename)
        if declared is not None:
            return declared
    return cik(ticker, user_agent, refresh)
