"""Build the eval set: download each eval company's latest 10-Ks from EDGAR, keep the HTML, ingest one at a time.

The eval set spans different business models (banks, insurers and REITs left out: a UFCF DCF does not fit them),
so statement layouts the first companies never showed get tested. Each filing is saved under
`data/sec_filings/<TICKER>/` and ingested through the normal pipeline (parse -> chunk -> embed -> store).

The run is slow on purpose and never stops halfway: SEC calls are spaced out, every download and ingestion is
retried with growing waits, a filing that still fails is reported at the end while the run moves on, and a
filing already ingested (same ticker and period end) or already downloaded is skipped, so a rerun resumes.

Usage (inside the backend container; SEC_USER_AGENT is needed to download):
    docker exec -e SEC_USER_AGENT="Name email@example.com" finance_agent python -m evals.ingest_eval_set \
        [--tickers WMT KO] [--years 3] [--dry-run]
"""

import argparse
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

import requests

from app.database import SessionLocal
from app.models import Document
from app.services.ingestion.pipeline import SECIngestionPipeline
from app.services.ingestion.sec_parser import FilingMetadataError
from evals.extraction.sec_xbrl import cik

EVAL_SET = {
    "AAPL": "Apple (iPhone, Mac and services)",
    "AMZN": "Amazon (online retail and AWS cloud)",
    "NVDA": "NVIDIA (AI and graphics chips)",
    "TSLA": "Tesla (electric cars and batteries)",
    "WMT": "Walmart (big-box and grocery retail)",
    "JNJ": "Johnson & Johnson (drugs and medical devices)",
    "PFE": "Pfizer (prescription drugs and vaccines)",
    "CAT": "Caterpillar (construction and mining machinery)",
    "HON": "Honeywell (aerospace and industrial automation)",
    "MSFT": "Microsoft (software, Azure cloud, Xbox)",
    "ADBE": "Adobe (creative and document subscription software)",
    "PG": "Procter & Gamble (household brands)",
    "KO": "Coca-Cola (drink concentrates sold to bottlers)",
    "CVX": "Chevron (oil and gas production and refining)",
    "AMD": "Advanced Micro Devices (CPU and GPU chips)",
}
YEARS = 3

FILINGS_DIR = Path(__file__).resolve().parents[1] / "data" / "sec_filings"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
OLDER_SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL ="https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

# The SEC allows 10 requests a second; one a second stays far below it.
SEC_PAUSE_SECONDS = 1
# A gap between filings keeps the embedding calls of one filing from running into the next.
FILING_PAUSE_SECONDS = 15
# Waits before each retry of a failed download or ingestion (rate limits, timeouts, gateway errors).
RETRY_WAITS_SECONDS = (30, 120, 300)

logger = logging.getLogger("finance_agent.evals.ingest_eval_set")


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    accession: str
    document: str
    period_end: str

    @property
    def path(self) -> Path:
        return FILINGS_DIR / self.ticker / self.document


def _say(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def _with_retries(what: str, action: Callable[[], object]) -> object:
    """Runs `action`, retrying after each wait in RETRY_WAITS_SECONDS; the last failure is raised."""
    for attempt, wait in enumerate((*RETRY_WAITS_SECONDS, None), start=1):
        try:
            return action()
        except FilingMetadataError:
            raise  # the filing does not identify itself; retrying cannot help
        except Exception as error:
            if wait is None:
                raise
            _say(f"  {what} failed (attempt {attempt}): {error!s:.300}. Retrying in {wait}s.")
            time.sleep(wait)
    raise AssertionError("unreachable")


def _sec_get(url: str, user_agent: str) -> requests.Response:
    def get() -> requests.Response:
        time.sleep(SEC_PAUSE_SECONDS)
        response = requests.get(url, headers={"User-Agent": user_agent}, timeout=60)
        response.raise_for_status()
        return response

    return _with_retries(f"GET {url}", get)


def _ten_ks(ticker: str, company_cik: int, page: dict) -> List[Filing]:
    return [
        Filing(ticker, company_cik, accession, document, period_end)
        for form, accession, document, period_end in zip(
            page["form"], page["accessionNumber"], page["primaryDocument"], page["reportDate"]
        )
        if form == "10-K"
    ]


def latest_10ks(ticker: str, user_agent: str, years: int) -> List[Filing]:
    """The company's latest `years` original 10-Ks (amendments left out), newest first.

    The submissions file lists only the latest ~1,000 filings; a heavy filer pushes its 10-Ks onto the
    older pages it names under `files`, read newest first until enough 10-Ks are found.
    """
    company_cik = cik(ticker, user_agent, refresh=False)
    filings_index = _sec_get(SUBMISSIONS_URL.format(cik=company_cik), user_agent).json()["filings"]
    filings = _ten_ks(ticker, company_cik, filings_index["recent"])
    for older in filings_index.get("files", []):
        if len(filings) >= years:
            break
        page = _sec_get(OLDER_SUBMISSIONS_URL.format(name=older["name"]), user_agent).json()
        filings += _ten_ks(ticker, company_cik, page)
    return filings[:years]


def download(filing: Filing, user_agent: str) -> Path:
    """The filing's HTML on disk, downloaded unless already saved."""
    if filing.path.exists():
        return filing.path
    url = ARCHIVE_URL.format(cik=filing.cik, accession=filing.accession.replace("-", ""), document=filing.document)
    content = _sec_get(url, user_agent).content
    filing.path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a download cut off halfway never leaves a broken file behind.
    partial = filing.path.with_suffix(".partial")
    partial.write_bytes(content)
    partial.replace(filing.path)
    return filing.path


def already_ingested(filing: Filing) -> bool:
    with SessionLocal() as db:
        return (
            db.query(Document)
            .filter(
                Document.ticker == filing.ticker,
                Document.filing_type == "10-K",
                Document.period_end_date == filing.period_end,
            )
            .first()
            is not None
        )


def ingest(path: Path) -> dict:
    def run() -> dict:
        with SessionLocal() as db:
            try:
                return SECIngestionPipeline(db=db).run(str(path))
            except Exception:
                db.rollback()
                raise

    return _with_retries(f"ingest {path.name}", run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=list(EVAL_SET), help="Eval companies to build (default: all).")
    parser.add_argument("--years", type=int, default=YEARS, help="Latest 10-Ks per company (default: %(default)s).")
    parser.add_argument("--dry-run", action="store_true", help="List what would be downloaded and ingested; change nothing.")
    args = parser.parse_args()

    user_agent = os.environ.get("SEC_USER_AGENT")
    if not user_agent:
        raise SystemExit('Set SEC_USER_AGENT, e.g. "Your Name you@example.com" (the SEC rejects anonymous calls).')
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    ingested: List[str] = []
    skipped: List[str] = []
    failed: List[str] = []
    for ticker in (t.upper() for t in args.tickers):
        _say(f"{ticker}: {EVAL_SET.get(ticker, 'not in the eval set')}")
        try:
            filings = latest_10ks(ticker, user_agent, args.years)
        except Exception as error:
            failed.append(f"{ticker}: filing list ({error!s:.200})")
            _say(f"  could not list the 10-Ks: {error!s:.300}")
            continue
        for filing in filings:
            label = f"{ticker} {filing.period_end} ({filing.document})"
            if already_ingested(filing):
                skipped.append(label)
                _say(f"  {label}: already ingested, skipped")
                continue
            if args.dry_run:
                _say(f"  {label}: would download and ingest")
                continue
            try:
                started = time.time()
                path = download(filing, user_agent)
                _say(f"  {label}: saved {path.stat().st_size / 1e6:.1f} MB, ingesting...")
                result = ingest(path)
                ingested.append(label)
                _say(
                    f"  {label}: ingested as FY{result.get('fiscal_year')}, {result.get('total_chunks')} chunks "
                    f"in {time.time() - started:.0f}s"
                )
            except Exception as error:
                failed.append(f"{label}: {error!s:.200}")
                _say(f"  {label}: FAILED after retries: {error!s:.300}")
            time.sleep(FILING_PAUSE_SECONDS)

    _say(f"Done. Ingested {len(ingested)}, skipped {len(skipped)}, failed {len(failed)}.")
    for line in failed:
        _say(f"  FAILED {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
