"""A filing's own calculation and presentation linkbases: how its concepts add up and how its statements are laid out.

An inline-XBRL 10-K ships, next to its .htm in the EDGAR folder, a calculation linkbase (`*_cal.xml`: which concepts sum
to which, with +1 / -1 weights, per statement or note) and a presentation linkbase (`*_pre.xml`: the order of the lines
of each statement and note, and which label each shows, e.g. the total or the negated label). Some filers embed both
in the company schema (`*.xsd`) instead; that file is then kept and read for both. They are the filing's own maths and
layout, the inputs of the extraction's maths and position checks.

The files are downloaded once from EDGAR (the SEC asks automated clients for a User-Agent naming who calls:
`SEC_USER_AGENT`, read from the environment), kept next to the stored .htm, and parsed into `filing_linkbase_arcs`.
A filing whose files are already stored needs no download.

Usage (inside the backend container; SEC_USER_AGENT in the container env when a file must be downloaded):
    docker exec research_terminal_backend python -m app.services.ingestion.linkbases [--ticker AAPL ...] [--totals-only]
"""

import argparse
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
from xml.etree import ElementTree

import requests
from sqlalchemy.orm import Session

from app.models import Document, FilingLinkbaseArc

FILINGS_DIR = Path(__file__).resolve().parents[3] / "data" / "sec_filings"
KINDS = {"calculation": "_cal.xml", "presentation": "_pre.xml"}
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FOLDER_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
PAUSE_SECONDS = 0.2  # the SEC allows 10 requests a second

_XLINK = "{http://www.w3.org/1999/xlink}"
_CIK = re.compile(r'name="dei:EntityCentralIndexKey"[^>]*>\s*0*(\d+)\s*<', re.IGNORECASE)

logger = logging.getLogger("finance_agent.ingestion.linkbases")


@dataclass(frozen=True)
class Arc:
    kind: str  # calculation | presentation
    role: str
    parent: str  # concept, e.g. us-gaap:Revenues
    child: str
    order: Optional[float]
    weight: Optional[float]
    preferred_label: Optional[str]


def _concept(href: str) -> str:
    """'aapl-20250927.xsd#us-gaap_Revenues' -> 'us-gaap:Revenues'."""
    fragment = href.rsplit("#", 1)[-1]
    prefix, _, name = fragment.partition("_")
    return f"{prefix}:{name}" if name else fragment


def _float(text: Optional[str]) -> Optional[float]:
    try:
        return None if text is None else float(text)
    except ValueError:
        return None


def parse_linkbase(content: bytes, kind: str) -> List[Arc]:
    """Every arc of a calculation or presentation linkbase file."""
    arc_name = "calculationArc" if kind == "calculation" else "presentationArc"
    link_name = "calculationLink" if kind == "calculation" else "presentationLink"
    arcs = []
    for link in ElementTree.fromstring(content).iter():
        if not link.tag.endswith(link_name):
            continue
        role = link.get(f"{_XLINK}role", "")
        labels = {loc.get(f"{_XLINK}label"): _concept(loc.get(f"{_XLINK}href", ""))
                  for loc in link if loc.tag.endswith("}loc")}
        for arc in link:
            if not arc.tag.endswith(arc_name):
                continue
            parent, child = labels.get(arc.get(f"{_XLINK}from")), labels.get(arc.get(f"{_XLINK}to"))
            if parent and child:
                arcs.append(Arc(kind, role, parent, child, _float(arc.get("order")),
                                _float(arc.get("weight")) if kind == "calculation" else None,
                                arc.get("preferredLabel") if kind == "presentation" else None))
    return arcs


def arc_rows(document_id: str, arcs: List[Arc]) -> List[FilingLinkbaseArc]:
    return [FilingLinkbaseArc(document_id=document_id, kind=a.kind, role=a.role, parent_concept=a.parent,
                              child_concept=a.child, order=a.order, weight=a.weight, preferred_label=a.preferred_label)
            for a in arcs]


def filing_cik(html: str) -> Optional[int]:
    match = _CIK.search(html)
    return int(match.group(1)) if match else None


def _get(url: str, user_agent: Optional[str]) -> requests.Response:
    if not user_agent:
        raise SystemExit("A download is needed: set SEC_USER_AGENT in the container env (the SEC rejects anonymous calls).")
    time.sleep(PAUSE_SECONDS)
    response = requests.get(url, headers={"User-Agent": user_agent}, timeout=30)
    response.raise_for_status()
    return response


def find_accession(cik: int, filename: str, user_agent: Optional[str]) -> Optional[str]:
    """The accession of the original 10-K whose primary document is `filename`, from the company's SEC submissions list
    (an amendment, 10-K/A, may reuse the document name; it is not the filing that was ingested)."""
    pages = [f"CIK{cik:010d}.json"]
    while pages:
        data = _get(SUBMISSIONS_URL.format(name=pages.pop(0)), user_agent).json()
        recent = data.get("filings", {}).get("recent", data)
        for accession, document, form in zip(recent.get("accessionNumber", []), recent.get("primaryDocument", []),
                                             recent.get("form", [])):
            if document == filename and form == "10-K":
                return accession
        pages.extend(page["name"] for page in data.get("filings", {}).get("files", []))
    return None


def stored_linkbases(directory: Path, stem: str) -> Dict[str, Path]:
    """The linkbase files already kept next to the .htm: `<stem>_cal.xml` and `<stem>_pre.xml`, or the schema
    `<stem>.xsd` holding both."""
    files = {kind: directory / f"{stem}{suffix}" for kind, suffix in KINDS.items()
             if (directory / f"{stem}{suffix}").exists()}
    schema = directory / f"{stem}.xsd"
    if len(files) < len(KINDS) and schema.exists():
        return {kind: schema for kind in KINDS}
    return files


def download_linkbases(cik: int, accession: str, directory: Path, stem: str, user_agent: Optional[str]) -> Dict[str, Path]:
    """Downloads the filing's calculation and presentation linkbases into `directory` as `<stem>_cal.xml` / `_pre.xml`."""
    folder = FOLDER_URL.format(cik=cik, accession=accession.replace("-", ""))
    names = [item["name"] for item in _get(folder + "index.json", user_agent).json()["directory"]["item"]]
    saved = {}
    for kind, suffix in KINDS.items():
        found = [name for name in names if name.lower().endswith(suffix)]
        if not found:
            continue
        path = directory / f"{stem}{suffix}"
        path.write_bytes(_get(folder + found[0], user_agent).content)
        saved[kind] = path
    schemas = [name for name in names if name.lower().endswith(".xsd")]
    if len(saved) < len(KINDS) and schemas:  # the linkbases are embedded in the company schema
        path = directory / f"{stem}.xsd"
        path.write_bytes(_get(folder + schemas[0], user_agent).content)
        return {kind: path for kind in KINDS}
    return saved


def load_document(db: Session, doc: Document, user_agent: Optional[str]) -> Dict[str, int]:
    """Stores (downloading when needed) and parses one filing's linkbases; returns arcs per kind."""
    html_path = FILINGS_DIR / doc.ticker / doc.source_filename
    stem = html_path.stem
    files = stored_linkbases(html_path.parent, stem)
    if len(files) < len(KINDS):
        cik = filing_cik(html_path.read_text(encoding="utf-8", errors="ignore"))
        if cik is None:
            raise ValueError(f"{doc.ticker} {doc.fiscal_year}: the filing names no CIK")
        doc.accession = doc.accession or find_accession(cik, doc.source_filename, user_agent)
        if doc.accession is None:
            raise ValueError(f"{doc.ticker} {doc.fiscal_year}: no SEC filing has {doc.source_filename} as its document")
        files = download_linkbases(cik, doc.accession, html_path.parent, stem, user_agent)
    return store_arcs(db, doc, files)


def store_arcs(db: Session, doc: Document, files: Dict[str, Path]) -> Dict[str, int]:
    """Parses the filing's linkbase files and stores their arcs in place of earlier ones; returns arcs per kind."""
    arcs = [arc for kind, path in files.items() for arc in parse_linkbase(path.read_bytes(), kind)]
    db.query(FilingLinkbaseArc).filter(FilingLinkbaseArc.document_id == doc.id).delete(synchronize_session=False)
    db.add_all(arc_rows(doc.id, arcs))
    db.commit()
    return {kind: sum(a.kind == kind for a in arcs) for kind in KINDS}


def main() -> int:
    from app.database import SessionLocal

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", action="append", help="limit to a ticker (repeatable)")
    parser.add_argument("--totals-only", action="store_true", help="print only the totals (for holdout filings)")
    args = parser.parse_args()
    user_agent = os.getenv("SEC_USER_AGENT")
    db = SessionLocal()
    totals: Dict[str, int] = {kind: 0 for kind in KINDS}
    missing, failed, done = [], [], 0
    try:
        query = db.query(Document).filter(Document.filing_type == "10-K")
        if args.ticker:
            query = query.filter(Document.ticker.in_([t.upper() for t in args.ticker]))
        for doc in query.order_by(Document.ticker, Document.fiscal_year).all():
            if not (FILINGS_DIR / doc.ticker / doc.source_filename).exists():
                missing.append(f"{doc.ticker} {doc.fiscal_year}")
                continue
            try:
                counts = load_document(db, doc, user_agent)
            except (ValueError, requests.RequestException) as error:
                db.rollback()
                failed.append(f"{doc.ticker} {doc.fiscal_year}" if not args.totals_only else "a filing")
                logger.warning("linkbases not loaded: %s", error if not args.totals_only else type(error).__name__)
                continue
            done += 1
            for kind, count in counts.items():
                totals[kind] += count
            if not args.totals_only:
                print(f"{doc.ticker} {doc.fiscal_year}: {json.dumps(counts)}", flush=True)
    finally:
        db.close()
    print(f"All: {done} filings, arcs {json.dumps(totals)}")
    if failed:
        print(f"Failed: {len(failed)}" + ("" if args.totals_only else f" ({', '.join(failed)})"))
    if missing:
        print(f"File not stored: {len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
