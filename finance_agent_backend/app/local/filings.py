"""Gets a company's latest 10-Ks from the SEC when the user asks about it, so that nobody has to upload a file."""

import logging
import tempfile
import threading
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

from app.agents.pipeline.contract import FiledCompany, FilingsUnavailable, Tell
from app.database import SessionLocal
from app.local.sec import Company, Filing, Sec
from app.models import ANNUAL_REPORT_FILING_TYPE, Document
from app.services.ai_usage import calling_agent, stop_if_refused
from app.services.ingestion.linkbases import store_arcs
from app.services.ingestion.pipeline import SECIngestionPipeline
from app.services.run_activity import recorded_step

YEARS = 3  # each 10-K also prints the two or three years before it
# A 10-K is due 60 to 90 days after the year it covers, so by then there is a newer one.
NEXT_10K_AFTER = timedelta(days=365 + 90)
REASON_LIMIT = 200  # characters

logger = logging.getLogger("finance_agent.local.filings")

_ONE_AT_A_TIME = threading.Lock()  # a second question about the same company waits instead of paying for it twice


def _stored_periods(ticker: str) -> List[str]:
    """Period ends of the ticker's stored 10-Ks, newest first."""
    with SessionLocal() as db:
        rows = db.query(Document.period_end_date).filter(
            Document.ticker == ticker, Document.filing_type == ANNUAL_REPORT_FILING_TYPE)
        return sorted((row[0] or "" for row in rows), reverse=True)


def _has_newer_10k(period_end: str) -> bool:
    try:
        return date.fromisoformat(period_end[:10]) + NEXT_10K_AFTER < date.today()
    except ValueError:
        return False


class LocalFilings:
    """A `FilingSource`. The AI calls that make a filing searchable belong to the chat turn that asked for it."""

    def __init__(self, folder: Path, contact_email: str):
        self._folder = folder
        self._sec = Sec(folder, contact_email)

    def __call__(self, ticker: str, tell: Tell) -> FiledCompany:
        ticker = ticker.strip().upper()
        if self._is_ready(ticker):
            return FiledCompany(ticker)
        with _ONE_AT_A_TIME:
            try:
                return self._get(ticker, tell)
            except FilingsUnavailable as error:
                if not _stored_periods(ticker):
                    raise
                return FiledCompany(ticker, f"{error} This uses the filings that were already stored.")

    def _unfinished(self, ticker: str) -> Path:
        """This file exists while a company's 10-Ks are being added, and stays when the app is stopped in the middle."""
        return self._folder / "unfinished" / f"10-K {ticker}"  # Windows takes no file named PRN or CON

    def _is_ready(self, ticker: str) -> bool:
        stored = _stored_periods(ticker)
        return bool(stored) and not _has_newer_10k(stored[0]) and not self._unfinished(ticker).exists()

    def _get(self, asked: str, tell: Tell) -> FiledCompany:
        company = self._sec.company(asked)
        # All share classes share one 10-K, so it is stored under one of them.
        ticker = next((each for each in company.tickers if _stored_periods(each)), company.tickers[0])
        if self._is_ready(ticker):
            return FiledCompany(ticker)
        filings = self._sec.latest_10ks(company, YEARS)
        if not filings:
            raise FilingsUnavailable(
                f"{company.name} has filed no 10-K with the SEC, and I can read only 10-Ks. Funds, and most companies based "
                "outside the US, file other forms.")
        unfinished = self._unfinished(ticker)
        unfinished.parent.mkdir(exist_ok=True)
        unfinished.touch()
        note = self._add_missing(company, ticker, filings, tell)
        unfinished.unlink()
        return FiledCompany(ticker, note)

    def _add_missing(self, company: Company, ticker: str, filings: List[Filing], tell: Tell) -> Optional[str]:
        """Newest first, and never an older one without it: a report on an old year must not pass for the latest."""
        stored = _stored_periods(ticker)
        missing = [filing for filing in filings if filing.period_end not in stored]
        failed = []
        for number, filing in enumerate(missing, start=1):
            tell(f"Getting the 10-K of {company.name} for the year to {filing.period_end} from the SEC "
                 f"({number} of {len(missing)})...")
            try:
                self._add(filing, ticker)
            except Exception as error:
                stop_if_refused()
                logger.exception("Could not add the 10-K of %s for %s", ticker, filing.period_end)
                if filing is filings[0]:
                    raise FilingsUnavailable(
                        f"The newest 10-K of {company.name} could not be added: {str(error)[:REASON_LIMIT]}") from error
                failed.append(filing.period_end)
        return f"The 10-K for the year to {' and '.join(failed)} could not be added." if failed else None

    def _add(self, filing: Filing, ticker: str) -> None:
        with calling_agent("ingestion"), recorded_step("ingestion"), SessionLocal() as db, \
                tempfile.TemporaryDirectory(prefix="research-terminal-", ignore_cleanup_errors=True) as folder:
            path = self._sec.download(filing, Path(folder))
            added = SECIngestionPipeline(db=db).run(str(path), ticker=ticker)
            document = db.get(Document, added["document_id"])
            document.accession = filing.accession
            db.commit()
            try:
                store_arcs(db, document, self._sec.download_linkbases(filing, path))
            except Exception:  # an uploaded filing has none either: the audit then has fewer checks to go by
                db.rollback()
                logger.warning("The sums of the 10-K of %s for %s could not be added", ticker, filing.period_end, exc_info=True)
