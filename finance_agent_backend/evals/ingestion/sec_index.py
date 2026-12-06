"""The SEC filing index (`submissions`): every 10-K a company filed, with its file name, period end and filing date.

The index is the answer key for which filing a stored document is and which fiscal year it covers. It is cached
on disk next to the XBRL answer key and refreshed only on request, like every SEC file the evals read.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from evals.extraction.sec_xbrl import cik, sec_get

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
OLDER_SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
ANNUAL_REPORT_FORMS = ("10-K", "10-K/A")


@dataclass(frozen=True)
class IndexedFiling:
    """One 10-K (or 10-K/A amendment) as the SEC lists it."""

    form: str
    accession: str
    document: str  # the primary HTML file, e.g. aapl-20250927.htm
    period_end: str  # the SEC's reportDate
    filed: str


def _annual_reports(page: Dict[str, Any]) -> List[IndexedFiling]:
    return [
        IndexedFiling(form, accession, document, period_end, filed)
        for form, accession, document, period_end, filed in zip(
            page["form"], page["accessionNumber"], page["primaryDocument"], page["reportDate"], page["filingDate"]
        )
        if form in ANNUAL_REPORT_FORMS
    ]


def annual_report_index(ticker: str, user_agent: Optional[str], refresh: bool = False,
                        company_cik: Optional[int] = None) -> Tuple[List[IndexedFiling], date]:
    """Every 10-K and 10-K/A the company filed, newest first, and the day the index was downloaded.

    The main submissions file lists only the latest ~1,000 filings; older ones sit on the pages it names under
    `files`, all read so an old stored 10-K is still found.
    """
    if company_cik is None:  # the filing's own CIK (evals.filing_cik) when known, else the ticker's
        company_cik = cik(ticker, user_agent, refresh)
    submissions, downloaded_on = sec_get(
        SUBMISSIONS_URL.format(cik=company_cik), f"CIK{company_cik:010d}-submissions.json", user_agent, refresh
    )
    filings = _annual_reports(submissions["filings"]["recent"])
    for older in submissions["filings"].get("files", []):
        page, _ = sec_get(OLDER_SUBMISSIONS_URL.format(name=older["name"]), older["name"], user_agent, refresh)
        filings += _annual_reports(page)
    return filings, downloaded_on
