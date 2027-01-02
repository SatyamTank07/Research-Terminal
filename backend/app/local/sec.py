"""What the local app asks the SEC: which company a ticker is, its latest 10-Ks, and their files."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import requests

from app.agents.pipeline.contract import FilingsUnavailable
from app.services.ingestion.linkbases import FOLDER_URL, PAUSE_SECONDS, SUBMISSIONS_URL, download_linkbases

COMPANIES_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANIES_FILE = "sec-companies.json"
COMPANIES_MAX_AGE_SECONDS = 24 * 3600
RETRY_WAITS_SECONDS = (2, 5)  # someone is waiting for the answer
TIMEOUT_SECONDS = 60
NOT_REACHED = "I could not reach the SEC to get the filings. Check the internet connection and ask again."
REFUSED = "The SEC refused the download. It does that for a few minutes after many requests; ask again later."


@dataclass(frozen=True)
class Company:
    cik: int
    name: str
    tickers: Tuple[str, ...]  # one per share class, the main one first


@dataclass(frozen=True)
class Filing:
    """One original 10-K as the SEC lists it."""

    cik: int
    accession: str
    document: str  # the main file, e.g. aapl-20250927.htm
    period_end: str


def _ten_ks(cik: int, page: dict) -> List[Filing]:
    """Amendments (10-K/A) are left out: most hold only a few pages."""
    rows = zip(page["form"], page["accessionNumber"], page["primaryDocument"], page["reportDate"])
    return [Filing(cik, accession, document, period_end) for form, accession, document, period_end in rows
            if form == "10-K" and document.lower().endswith((".htm", ".html"))]


class Sec:
    """`contact_email` goes with every request: the SEC asks automated visitors to say whom it can write to."""

    def __init__(self, folder: Path, contact_email: str):
        self._companies_path = folder / COMPANIES_FILE
        self._user_agent = f"Research Terminal {contact_email}"

    def _get(self, url: str) -> requests.Response:
        for wait in (*RETRY_WAITS_SECONDS, None):
            time.sleep(PAUSE_SECONDS)
            try:
                response = requests.get(url, headers={"User-Agent": self._user_agent}, timeout=TIMEOUT_SECONDS)
                if response.ok:
                    return response
                problem = REFUSED if response.status_code in (403, 429) else NOT_REACHED
            except requests.RequestException:
                problem = NOT_REACHED
            if wait is None:
                raise FilingsUnavailable(problem)
            time.sleep(wait)
        raise AssertionError("unreachable")

    def _companies(self) -> List[dict]:
        """The SEC's list of listed companies, downloaded once a day; an older copy will do when the SEC does not answer."""
        path = self._companies_path
        if not path.exists() or time.time() - path.stat().st_mtime > COMPANIES_MAX_AGE_SECONDS:
            try:
                content = self._get(COMPANIES_URL).content
            except FilingsUnavailable:
                if not path.exists():
                    raise
            else:
                partial = path.with_suffix(".partial")  # a download cut off halfway never replaces the good copy
                partial.write_bytes(content)
                partial.replace(path)
        return list(json.loads(path.read_text(encoding="utf-8")).values())

    def company(self, ticker: str) -> Company:
        wanted = ticker.strip().upper().replace(".", "-").replace("/", "-")  # the SEC writes BRK-B
        companies = self._companies()
        cik = next((entry["cik_str"] for entry in companies if entry["ticker"].upper() == wanted), None)
        if cik is None:
            raise FilingsUnavailable(
                f"The SEC lists no company with the ticker {wanted}. I can research companies listed in the US; "
                "if this is one, please give me its ticker.")
        classes = [entry for entry in companies if entry["cik_str"] == cik]
        return Company(int(cik), classes[0]["title"], tuple(entry["ticker"].upper() for entry in classes))

    def latest_10ks(self, company: Company, years: int) -> List[Filing]:
        """Newest first. A company that files a lot has its older 10-Ks on further pages."""
        index = self._get(SUBMISSIONS_URL.format(name=f"CIK{company.cik:010d}.json")).json()["filings"]
        filings = _ten_ks(company.cik, index["recent"])
        for older in index.get("files", []):
            if len(filings) >= years:
                break
            filings += _ten_ks(company.cik, self._get(SUBMISSIONS_URL.format(name=older["name"])).json())
        return sorted(filings, key=lambda filing: filing.period_end, reverse=True)[:years]

    def download(self, filing: Filing, folder: Path) -> Path:
        path = folder / filing.document.rsplit("/", 1)[-1]
        url = FOLDER_URL.format(cik=filing.cik, accession=filing.accession.replace("-", "")) + filing.document
        path.write_bytes(self._get(url).content)
        return path

    def download_linkbases(self, filing: Filing, path: Path) -> Dict[str, Path]:
        return download_linkbases(filing.cik, filing.accession, path.parent, path.stem, self._user_agent)
