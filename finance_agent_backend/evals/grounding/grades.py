"""The grading sheet, kept in git: does each kept quote support the claim it stands under?

Code already checked that every quote is in the filing. Whether it proves the claim takes a reader. An entry is known by
its company, claim and quote, so a grade survives re-runs and is asked for once.

A quote supports its claim only when the quote alone states the claim's specific main point; a missing side detail is
fine. Not enough: a size without the risk ("62% of revenue"), a lawsuit without the harm, "highly competitive" when the
claim names who, or "such events" without saying which.
"""

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from evals.grounding.checks import ChunkText, unchecked_sentences
from evals.grounding.reports import StoredReport
from evals.grounding.score import QuoteGrades

SHEET = Path(__file__).resolve().parent / "grades.json"
VERDICTS = ("supports", "does not support", "unclear")
CONTEXT_CHARS = 350
SEED = 20261224
SAMPLE = 20
Entry = Dict[str, Any]


def kept_quotes(report: StoredReport, chunk_text: ChunkText) -> List[Entry]:
    """Every kept quote with the claim it supports. A claim that is only the quote itself needs no grade and is left out;
    under a title that says more than the quote, it is still a claim."""
    entries: Dict[str, Entry] = {}
    for agent, about, claim, chunk_id, quote in _claims(report):
        if _bare(claim) == _bare(quote):
            continue
        key = _key(report.ticker, claim, quote)
        entries.setdefault(key, {
            "id": key, "ticker": report.ticker, "agent": agent, "about": about, "claim": claim, "quote": quote,
            "around": _around(quote, chunk_text(chunk_id)), "verdict": None, "reason": "", "user_checked": False,
        })
    return list(entries.values())


def _claims(report: StoredReport) -> Iterator[Tuple[str, str, str, str, str]]:
    moat, risk = report.outputs.get("business_moat"), report.outputs.get("risk_audit")
    if moat is not None:
        segments = {m.segment_name: f"{m.moat_type} in {m.segment_name}: {m.moat_rationale}" for m in moat.segment_specific_moats}
        claims = {
            "primary_moat": lambda e: f"Primary moat, {moat.economic_moat_type}: {moat.moat_rationale}",
            "secondary_moat": lambda e: f"Secondary moat: {e.subject}",
            "segment_moat": lambda e: segments.get(e.subject, f"Moat of the {e.subject} segment"),
            "competitive_threat": lambda e: e.subject or "",
            "pricing_power": lambda e: moat.pricing_power_assessment,
            "customer_concentration": lambda e: moat.customer_concentration,
        }
        for e in moat.evidence:
            if e.subject != "code_screened":  # picked by code from the filing, not a model's claim
                yield "strategist", e.claim, claims[e.claim](e), e.chunk_id, e.quote
    if risk is not None:
        for item in risk.identified_risks:
            for e in item.evidence:
                yield "risk", "risk", f"{item.risk_title}: {item.risk_summary}", e.chunk_id, e.quote
            if item.mitigation_evidence is not None and item.mitigating_factors:
                yield "risk", "mitigation", item.mitigating_factors, item.mitigation_evidence.chunk_id, item.mitigation_evidence.quote


def _bare(text: str) -> str:
    """The words alone, without the frame code puts around a quote it shows as the claim. Filings print "75 %" where a
    claim says "75%"."""
    return "".join(text.removeprefix("Filing states:").split()).strip('"“”.')


def _key(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def _around(quote: str, text: str) -> str:
    at = max(text.find(quote.split("…")[0].strip()), 0)  # a quote may skip words of the filing
    return " ".join(text[max(0, at - CONTEXT_CHARS):at + len(quote) + CONTEXT_CHARS].split())


def sampled_sentences(reports: Sequence[StoredReport], count: int = SAMPLE) -> List[Entry]:
    """The same random report sentences every time, out of those no check looked at."""
    pool = [(r.ticker, field, sentence) for r in reports for field, sentence in unchecked_sentences(r)[0]]
    picked = random.Random(SEED).sample(pool, min(count, len(pool)))
    return [{"id": _key(*entry), "ticker": entry[0], "field": entry[1], "sentence": entry[2], "verdict": None, "reason": "",
             "user_checked": False} for entry in picked]


def read_sheet(path: Path = SHEET) -> Dict[str, List[Entry]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"quotes": [], "sentences": []}


def add_to_sheet(quotes: Sequence[Entry], sentences: Sequence[Entry], path: Path = SHEET) -> int:
    """Adds what the sheet does not hold yet; nothing already there is touched."""
    sheet, added = read_sheet(path), 0
    for name, entries in (("quotes", quotes), ("sentences", sentences)):
        held = {entry["id"] for entry in sheet[name]}
        new = [entry for entry in entries if entry["id"] not in held]
        sheet[name] += new
        added += len(new)
    path.write_text(json.dumps(sheet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return added


def grade_quotes(entries: Sequence[Entry], sheet: Dict[str, List[Entry]]) -> QuoteGrades:
    held = {entry["id"]: entry["verdict"] for entry in sheet["quotes"]}
    verdicts: List[Optional[str]] = [held.get(entry["id"]) for entry in entries]
    unknown = {v for v in verdicts if v is not None} - set(VERDICTS)
    if unknown:
        raise ValueError(f"unknown verdict(s) in the grading sheet: {sorted(unknown)}")
    return QuoteGrades(supports=verdicts.count("supports"), fails=verdicts.count("does not support"),
                       unclear=verdicts.count("unclear"), waiting=verdicts.count(None))


def for_the_user(sheet: Dict[str, List[Entry]], count: int = SAMPLE) -> List[Entry]:
    """What a second reader checks, out of the quotes they have not seen yet: every one not graded as support, and a fixed
    random sample of those that are."""
    graded = [entry for entry in sheet["quotes"] if entry["verdict"] is not None and not entry["user_checked"]]
    good = [entry for entry in graded if entry["verdict"] == "supports"]
    return [e for e in graded if e["verdict"] != "supports"] + random.Random(SEED).sample(good, min(count, len(good)))
