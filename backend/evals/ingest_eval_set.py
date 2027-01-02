"""Build the eval set: download each eval company's latest 10-Ks from EDGAR, keep the HTML, ingest one at a time.

The eval set spans different business models (banks, insurers and REITs left out: a UFCF DCF does not fit them),
so statement layouts the first companies never showed get tested. Each filing is saved under
`data/sec_filings/<TICKER>/` and ingested through the normal pipeline (parse -> chunk -> embed -> store).

The run is slow on purpose and never stops halfway: SEC calls are spaced out, every download and ingestion is
retried with growing waits, a filing that still fails is reported at the end while the run moves on, and a
filing already ingested (same ticker and period end) or already downloaded is skipped, so a rerun resumes.

`--reingest-sample` instead ingests the fixed ingestion-fix sample (`evals.ingestion.sample`) again from the HTML
already saved, replacing what is stored (`--reingest-all`: every stored eval filing, or those of `--tickers`), so a parser change can be measured on it; it calls neither the SEC nor skips.

Usage (inside the backend container; SEC_USER_AGENT is needed to download):
    docker exec -e SEC_USER_AGENT="Name email@example.com" research_terminal_backend python -m evals.ingest_eval_set \
        [--tickers WMT KO] [--years 3] [--dry-run]
    docker exec research_terminal_backend python -m evals.ingest_eval_set --reingest-sample | --reingest-all [--dry-run]
"""

import argparse
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import requests

from app.database import SessionLocal
from app.models import Document
from app.services.ingestion.pipeline import FilingConflictError, SECIngestionPipeline
from app.services.ingestion.sec_parser import FilingMetadataError
from evals.extraction.sec_xbrl import cik
from evals.ingestion.sample import SAMPLE
from evals.ingestion.stored import stored_10ks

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

# The former holdouts: the first shaped some ingestion rules, the second (from COST on) had its extraction details read in
# a review, the third (from FOXA on, seed 20261213) was opened on 2026-12-22 to study its wrong values after three
# scored runs. None measures generalization any more. Seen, still scored on request (`--dev`) and reported
# on its own, never part of a baseline. Latest 10-K each.
DEV_SET = {
    "GE": "GE Aerospace (integrated report with a Form 10-K cross-reference index)",
    "XOM": "Exxon Mobil (financial section with its own table of contents)",
    "ORCL": "Oracle (software; fiscal year ends May 31)",
    "ABBV": "AbbVie (pharmaceuticals)",
    "DE": "Deere (machinery and a finance arm; 52/53-week year ending early November)",
    "LOW": "Lowe's (home-improvement retail; fiscal year ends about February 1)",
    "COST": "Costco (membership warehouse retail; 52/53-week year ending about September 1)",
    "NKE": "Nike (footwear and apparel; fiscal year ends May 31)",
    "CSCO": "Cisco (networking equipment and software; 52/53-week year ending late July)",
    "VZ": "Verizon (telecom; heavy debt and spectrum licenses)",
    "UNP": "Union Pacific (railroad; capital-heavy)",
    "MCD": "McDonald's (franchised restaurants; negative shareholders' equity)",
    # Drawn as FOX (Class B, one ticker per company); the filing stores the company under its Class A ticker.
    "FOXA": "Fox Corporation (news, sports and broadcast TV; two share classes; fiscal year ends June 30)",
    "RL": "Ralph Lauren (apparel and luxury brands; 52/53-week year ending about March 31)",
    "ADM": "Archer Daniels Midland (agricultural commodity processing and trading)",
    "EXE": "Expand Energy (natural gas production)",
    "ALGN": "Align Technology (clear aligners and dental scanners)",
    "MMM": "3M (diversified industrial products)",
    "STX": "Seagate Technology (hard drives; 52/53-week year ending about June 30)",
    "CRH": "CRH (building materials and aggregates)",
    "ATO": "Atmos Energy (regulated natural gas utility; fiscal year ends September 30)",
    "WYNN": "Wynn Resorts (casino resorts)",
    "ZBRA": "Zebra Technologies (barcode scanners, mobile computers and printers)",
    "TRGP": "Targa Resources (natural gas pipelines and processing)",
}

# Companies never looked at while fixing ingestion or extraction: they show whether the fixes generalize. Drawn by
# evals/holdout_draw.py (seed 20261222, S&P 500 snapshot of 2026-12-13) on 2026-12-22, before the details of the
# holdout before it were read: one per sector plus 3 extras. Scored only on request
# (`--holdout`), aggregate scores only, never part of a baseline. Latest 10-K each. Dominion Energy's 10-K could not be
# ingested (its registrant name is not found); it stays listed, so a run says that a company is left out.
HOLDOUT = {
    # Drawn as NWS (Class B); the filing stores the company under its Class A ticker.
    "NWSA": "News Corp", "ORLY": "O'Reilly Automotive", "MDLZ": "Mondelez International", "EQT": "EQT Corporation",
    "BDX": "Becton Dickinson", "ALLE": "Allegion", "OKTA": "Okta", "PKG": "Packaging Corporation of America",
    "D": "Dominion Energy", "KEYS": "Keysight Technologies", "HSY": "Hershey", "VRTX": "Vertex Pharmaceuticals",
}

# Drawn by `no_operating_line_draw` (latest 10-K with no operating income tag) to check the operating-income
# derivation on unseen filers; scored once, aggregate only. Latest 10-K each; never a source for a fix.
NO_OPERATING_LINE_CHECK = {
    "OXY": "Occidental Petroleum", "SRE": "Sempra", "GPC": "Genuine Parts Company", "IBM": "IBM", "BIIB": "Biogen",
    "PHM": "PulteGroup", "Q": "Qnity Electronics", "CASY": "Casey's", "BMY": "Bristol Myers Squibb",
    "PSX": "Phillips 66",
}

# Drawn by `no_debt_line_draw` (latest 10-K tagging no debt at its year-end) to check the "no debt anywhere means 0"
# rule on unseen filers; scored once, aggregate only. Latest 10-K each; never a source for a fix.
NO_DEBT_LINE_CHECK = {
    "PSTG": "Everpure (filed as Pure Storage)", "CPRT": "Copart", "CMG": "Chipotle Mexican Grill", "WSM": "Williams-Sonoma", "PLTR": "Palantir",
    "TPL": "Texas Pacific Land", "DECK": "Deckers Brands", "MPWR": "Monolithic Power Systems", "DDOG": "Datadog",
    "RDDT": "Reddit",
}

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
        except (FilingMetadataError, FilingConflictError):
            raise  # the filing does not identify itself, or its year is already stored from another file: a retry cannot help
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


def reingest_sample(dry_run: bool) -> Tuple[List[str], List[str]]:
    """Ingest each sample filing again from its saved HTML; (ingested, failed) labels. Nothing is downloaded."""
    return _reingest(SAMPLE, dry_run)


def reingest_all(dry_run: bool, tickers: Optional[Sequence[str]] = None) -> Tuple[List[str], List[str]]:
    """Ingest every stored 10-K of the eval companies (or of `tickers`) again from its saved HTML; (ingested, failed)."""
    wanted = {t.upper() for t in tickers} if tickers else set(EVAL_SET)
    return _reingest([(f.ticker, f.fiscal_year) for f in stored_10ks() if f.ticker in wanted], dry_run)


def _reingest(wanted: Sequence[Tuple[str, int]], dry_run: bool) -> Tuple[List[str], List[str]]:
    stored = {(f.ticker, f.fiscal_year): f for f in stored_10ks()}
    ingested: List[str] = []
    failed: List[str] = []
    for ticker, fiscal_year in wanted:
        filing = stored.get((ticker, fiscal_year))
        if filing is None:
            failed.append(f"{ticker} {fiscal_year}: not stored")
            _say(f"{ticker} {fiscal_year}: not stored, nothing to re-ingest")
            continue
        path = FILINGS_DIR / ticker / filing.source_filename
        label = f"{filing.label} ({filing.source_filename})"
        if not path.exists():
            failed.append(f"{label}: no saved HTML at {path}")
            _say(f"{label}: no saved HTML at {path}")
            continue
        if dry_run:
            _say(f"{label}: would ingest again from {path}")
            continue
        try:
            started = time.time()
            result = ingest(path)
            ingested.append(label)
            _say(f"{label}: ingested as FY{result.get('fiscal_year')}, {result.get('total_chunks')} chunks in {time.time() - started:.0f}s")
        except Exception as error:
            failed.append(f"{label}: {error!s:.200}")
            _say(f"{label}: FAILED after retries: {error!s:.300}")
        time.sleep(FILING_PAUSE_SECONDS)
    return ingested, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=list(EVAL_SET), help="Eval companies to build (default: all).")
    parser.add_argument("--years", type=int, default=YEARS, help="Latest 10-Ks per company (default: %(default)s).")
    parser.add_argument("--dry-run", action="store_true", help="List what would be downloaded and ingested; change nothing.")
    parser.add_argument("--reingest-sample", action="store_true", help="Ingest the ingestion-fix sample again from its saved HTML.")
    parser.add_argument("--reingest-all", action="store_true", help="Ingest every stored eval filing again from its saved HTML.")
    args = parser.parse_args()

    if args.reingest_sample or args.reingest_all:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
        ingested, failed = reingest_all(args.dry_run, args.tickers) if args.reingest_all else reingest_sample(args.dry_run)
        _say(f"Done. Ingested {len(ingested)}, failed {len(failed)}.")
        for line in failed:
            _say(f"  FAILED {line}")
        return 1 if failed else 0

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
