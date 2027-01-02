"""Checks on what a report kept, made by code: is a cited figure printed in its table, which model-written texts hold a
figure no check looks at, and which report sentences rest on nothing checked."""

import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from app.agents.shared.citations import CitationRegistry
from app.agents.shared.facts import SLOT, Fact, FactList, has_support, split_sentences
from app.agents.shared.figures import contains_figure
from app.agents.specialized.lead_synthesizer.report_citations import ReportCiter
from app.agents.specialized.lead_synthesizer.write import run_facts, verified_quotes
from evals.grounding.reports import StoredReport

ChunkText = Callable[[str], str]
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SCALES = (1e-3, 1.0, 1e3, 1e6)  # facts are in millions; filings print billions, millions, thousands or single units


@dataclass(frozen=True)
class FigureCitation:
    fact_id: str
    value: float
    printed: bool


@dataclass(frozen=True)
class FigureText:
    """A model-written text that states a figure; `checked` when the older figure check read it."""

    where: str
    text: str
    checked: bool


def printed_in(value: float, text: str, row: Optional[str] = None) -> bool:
    """True when `text` prints exactly `value` (in millions), whatever its scale; with `row`, only in the table row of
    that name. The value was read from there, so nothing is rounded: a near number is another number. Signs are
    ignored: tables use brackets."""
    if row is not None:
        rows = (line.strip().strip("|").partition("|") for line in text.split("\n") if line.strip().startswith("|"))
        text = "\n".join(cells for name, _, cells in rows if _squeeze(name) == _squeeze(row))
    numbers = [float(m.replace(",", "")) for m in _NUMBER.findall(text)]
    return any(math.isclose(number, abs(value) * scale, rel_tol=1e-9) for scale in _SCALES for number in numbers)


def _squeeze(text: str) -> str:
    return " ".join(text.split()).lower()


def figure_citations(report: StoredReport, chunk_text: ChunkText) -> List[FigureCitation]:
    """Each figure the report's prose cites that one filing row prints. A computed figure (a margin, a sum of rows) is
    left out: no table prints it."""
    facts = _facts(report)
    citer = ReportCiter(CitationRegistry(), report.fiscal_year, **_artifacts(report))
    used = dict.fromkeys(fact_id for text in report.prose_slots.values() for _, fact_id, _ in SLOT.findall(text))
    found = []
    for fact in (facts.get(fact_id) for fact_id in used):
        if not isinstance(fact, Fact) or not _is_one_row(fact, report):
            continue
        spec = citer._fact_spec(fact.source)
        if spec is not None:
            row = _provenance(fact, report)["labels"][0] if fact.source[0] == "field" else None
            printed = any(printed_in(fact.value, chunk_text(chunk_id), row) for chunk_id in spec.chunk_ids)
            found.append(FigureCitation(fact.id, fact.value, printed))
    return found


def _is_one_row(fact: Fact, report: StoredReport) -> bool:
    if fact.unit not in ("usd_m", "shares_m") or not isinstance(fact.source, tuple) or fact.value == 0:
        return False
    if fact.source[0] == "chunks":
        return True
    if fact.source[0] != "field":
        return False
    entry = _provenance(fact, report)
    return entry.get("status") == "picked" and len(entry.get("labels") or []) == 1


def _provenance(fact: Fact, report: StoredReport) -> Dict[str, Any]:
    fields = report.outputs["financial_audit"].data_quality.field_provenance or {}
    return fields.get(f"FY{fact.source[2] or report.fiscal_year}.{fact.source[1]}") or {}


def figure_texts(report: StoredReport) -> List[FigureText]:
    """Texts of the Strategist and the Risk Analyst that state a figure."""
    return [FigureText(where, text, checked) for where, text, checked in _claim_texts(report) if contains_figure(text)]


def _claim_texts(report: StoredReport) -> Iterator[Tuple[str, str, bool]]:
    moat, risk = report.outputs.get("business_moat"), report.outputs.get("risk_audit")
    if moat is not None:
        yield "pricing power", moat.pricing_power_assessment, True
        yield "customer concentration", moat.customer_concentration, True
        yield "business summary", moat.business_summary, False
        yield "revenue architecture", moat.revenue_architecture, False
        yield "moat rationale", moat.moat_rationale, False
        for threat in moat.competitive_threats:
            yield "competitive threat", threat, False
    if risk is not None:
        yield "primary threat", risk.primary_existential_threat, False
        for item in risk.identified_risks:
            yield f"{item.risk_id} exposure", item.quantified_exposure or "", True
            yield f"{item.risk_id} summary", item.risk_summary, False
            yield f"{item.risk_id} mitigation", item.mitigating_factors or "", False


def unchecked_sentences(report: StoredReport) -> Tuple[List[Tuple[str, str]], int]:
    """(field, sentence) of every report sentence with neither a fact slot nor a matching filing quote, and how many
    sentences the report's prose has. No screen looks at the first kind, so no drop rate shows them."""
    facts, quotes = _facts(report), verified_quotes(report.outputs.get("business_moat"), report.outputs.get("risk_audit"))
    bare, total = [], 0
    for key, text in report.prose_slots.items():
        for sentence in _sentences(text):
            total += 1
            if not has_support(sentence, facts, quotes):
                bare.append((key, sentence))
    return bare, total


def _sentences(text: str) -> List[str]:
    lines = (re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", line) for line in text.split("\n"))
    return [s for line in lines for s in split_sentences(line) if s.strip()]


def _facts(report: StoredReport) -> FactList:
    o = report.outputs
    return run_facts(o.get("financial_audit"), o.get("forecast"), o.get("dcf_valuation"), o.get("business_moat"))


def _artifacts(report: StoredReport) -> Dict[str, Any]:
    keys = ("financial_audit", "business_moat", "risk_audit", "forecast", "dcf_valuation")
    return {key: report.outputs.get(key) for key in keys}


def filing_text() -> ChunkText:
    """Reads chunks from the database, each once. A chunk that no longer exists reads as empty."""
    from app.database import SessionLocal
    from app.models import DocumentChunk

    held: Dict[str, str] = {}

    def read(chunk_id: str) -> str:
        if chunk_id not in held:
            with SessionLocal() as db:
                row = db.get(DocumentChunk, chunk_id)
                held[chunk_id] = row.content if row is not None else ""
        return held[chunk_id]

    return read
