"""The segment and revenue-line figures later writers may cite, built from the code-extracted tables.

Ids follow the filing's own names through one rule: `segment_<name>_<line>_FY<year>` for a reportable segment and
`revenue_line_<name>_<line>_FY<year>` for a product or service line, so a segment and a revenue line that share a name
(AWS) stay apart. The label names the filing's own profit measure, because one filer reports operating income per
segment and another gross profit. Every figure cites the table it was read from; a computed change has no source.

A table whose newest year is not the filing's fiscal year offers nothing. Some filers name a year by the calendar year
it starts in ("fiscal 2025" ends in February 2026), while the audit names it by the year it ends in, so the same label
would put a segment beside another year's total.
"""

import re
import unicodedata
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from app.agents.shared.facts import FactList, change_id
from app.agents.specialized.business_strategist.modules.revenue_mix import RevenueLineFigure, SegmentFigure
from app.agents.specialized.business_strategist.state_business_strategist import BusinessMoatOutput

SEGMENT_SOURCE = "Reported in the segment note (ASC 280)"
REVENUE_LINE_SOURCE = "Reported in the revenue disaggregation table (ASC 606)"
MAX_NAME_CHARS = 48  # a long id is a slot the model miscopies

Row = Tuple[str, Optional[str]]  # (printed name, parent line)


def strategy_facts(moat: BusinessMoatOutput) -> FactList:
    """Revenue, share, growth and profit of every segment and revenue line, by fiscal year."""
    facts = FactList()
    if _years_match(moat.segment_financials, moat.fiscal_year):
        _add_segments(facts, moat.segment_financials)
    if _years_match(moat.revenue_lines, moat.fiscal_year):
        _add_revenue_lines(facts, moat.revenue_lines)
    return facts


def _years_match(figures: Sequence[SegmentFigure | RevenueLineFigure], fiscal_year: int) -> bool:
    return bool(figures) and max(f.fiscal_year for f in figures) == fiscal_year


def _add_segments(facts: FactList, figures: List[SegmentFigure]) -> None:
    names = _name_ids((f.segment_name, None) for f in figures)
    for f in figures:
        line, year = f"segment_{names[(f.segment_name, None)]}", f.fiscal_year
        name = f"{f.segment_name} segment" if f.reportable else f"{f.segment_name} (not a reportable segment)"
        measure = (f.profit_measure or "segment profit").strip()
        measure = measure[:1].lower() + measure[1:]
        source = ("chunks", (f.source_chunk_id,), SEGMENT_SOURCE)
        if f.reportable or f.revenue:  # an unallocated line with no revenue has only a cost to state
            _add_revenue(facts, line, name, f, source, f.segment_name)
        facts.add_period(f"{line}_profit", f"{name} {measure}", year, f.segment_profit, "usd_m", source,
                         f.segment_name)
        facts.add_period(f"{line}_margin", f"{name} margin ({measure} / segment revenue)", year,
                         f.profit_margin_pct, "pct", source, f.segment_name)
        facts.add_period(f"{line}_profit_share", f"{name} share of the segments' total {measure}", year,
                         f.profit_share_pct, "pct", source, f.segment_name)
    for f in figures:
        line = f"segment_{names[(f.segment_name, None)]}"
        facts.add_change(f"{line}_profit", f"{f.segment_name} segment profit", f.fiscal_year, f.fiscal_year - 1)
        facts.add_change(f"{line}_margin", f"{f.segment_name} segment margin", f.fiscal_year, f.fiscal_year - 1)


def _add_revenue_lines(facts: FactList, figures: List[RevenueLineFigure]) -> None:
    names = _name_ids((f.name, f.parent) for f in figures)
    for f in figures:
        name = f"{f.name} revenue line" + (f" (part of {f.parent})" if f.parent else "")
        _add_revenue(facts, f"revenue_line_{names[(f.name, f.parent)]}", name, f,
                     ("chunks", (f.source_chunk_id,), REVENUE_LINE_SOURCE), f.name)


def _add_revenue(
    facts: FactList, line: str, name: str, f: SegmentFigure | RevenueLineFigure, source: Tuple, subject: str,
) -> None:
    year = f.fiscal_year
    facts.add_period(f"{line}_revenue", f"{name}, revenue", year, f.revenue, "usd_m", source, subject)
    facts.add_period(f"{line}_revenue_share", f"{name}, share of total revenue", year, f.revenue_share_pct, "pct", source,
                     subject)
    facts.add(change_id(f"{line}_revenue", year), f"{name}, revenue % change FY{year - 1} to FY{year}",
              f.revenue_growth_pct, "pct", year, source, subject, year - 1)


def _name_ids(rows: Iterable[Row]) -> Dict[Row, str]:
    """Each distinct row's id part, the same in every year. Rows whose names read the same ("Other" under two
    parents) take their parent's name too, and a number when that is not enough."""
    distinct = list(dict.fromkeys(rows))
    slugs = [_slug(name) for name, _ in distinct]
    ids: Dict[Row, str] = {}
    taken: set = set()
    for (name, parent), slug in zip(distinct, slugs):
        base = f"{_slug(parent)}_{slug}" if parent and slugs.count(slug) > 1 else slug
        candidate, n = base, 2
        while candidate in taken:
            candidate, n = f"{base}_{n}", n + 1
        taken.add(candidate)
        ids[(name, parent)] = candidate
    return ids


def _slug(name: str) -> str:
    """"Compute & Networking" -> "compute_and_networking"; accents are dropped, other scripts become "unnamed"."""
    plain = unicodedata.normalize("NFKD", name.replace("&", " and ")).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_")
    if len(slug) > MAX_NAME_CHARS:
        slug = slug[:MAX_NAME_CHARS + 1].rpartition("_")[0] or slug[:MAX_NAME_CHARS]  # cut between words
    return slug or "unnamed"


__all__ = ["REVENUE_LINE_SOURCE", "SEGMENT_SOURCE", "strategy_facts"]
