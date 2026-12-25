"""Adds up a set of reports: how much each model made up, how much its checks removed, and what reached the reader.

Two kinds of number. Drop rates describe the model, are taken before any repair, and have no pass mark: a high one also
means the checks work. What reached the reader has pass marks, and the share of kept quotes that support their claim is
the layer's score.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from app.agents.pipeline.grounding import EvidenceCounts
from app.agents.shared.prose_counts import ProseCounts, add_counts
from evals.grounding.checks import ChunkText, FigureCitation, FigureText, figure_citations, figure_texts, unchecked_sentences
from evals.grounding.reports import StoredReport

SUPPORT_MARK = 0.95
EVIDENCE_AGENTS = ("strategist", "risk")
WRITERS = ("auditor", "forecast", "valuation", "synthesizer")


def share(part: int, whole: int) -> Optional[float]:
    return part / whole if whole else None


@dataclass(frozen=True)
class QuoteGrades:
    """Hand grades of the kept quotes; an unclear one does not count as support."""

    supports: int = 0
    fails: int = 0
    unclear: int = 0
    waiting: int = 0

    @property
    def share(self) -> Optional[float]:
        return share(self.supports, self.supports + self.fails + self.unclear)


@dataclass
class GroundingScore:
    tickers: List[str] = field(default_factory=list)
    evidence: Dict[str, EvidenceCounts] = field(default_factory=dict)
    prose: Dict[str, ProseCounts] = field(default_factory=dict)
    citations: int = 0
    dead_citations: int = 0
    without_citations: List[str] = field(default_factory=list)  # reports whose citations were not built
    figures: List[FigureCitation] = field(default_factory=list)
    figure_texts: List[FigureText] = field(default_factory=list)
    unchecked: int = 0
    sentences: int = 0

    @property
    def invented(self) -> int:
        """Quotes the filing does not hold, and sentences with a figure or slot that exists nowhere."""
        return (sum(e.quotes_not_in_filing for e in self.evidence.values())
                + sum(p.invented for p in self.prose.values()))

    @property
    def written(self) -> int:
        return sum(e.quotes for e in self.evidence.values()) + sum(p.sentences for p in self.prose.values())

    @property
    def off_topic(self) -> int:
        return sum(e.quotes_off_topic for e in self.evidence.values())


def score(reports: Sequence[StoredReport], chunk_text: ChunkText) -> GroundingScore:
    total = GroundingScore()
    for report in reports:
        counts = report.grounding
        total.tickers.append(report.ticker)
        for agent, one in counts.evidence.items():
            held = total.evidence.get(agent, EvidenceCounts())
            total.evidence[agent] = EvidenceCounts(
                **{name: getattr(held, name) + getattr(one, name) for name in EvidenceCounts.model_fields})
        for writer, one in counts.prose.items():
            total.prose[writer] = add_counts([total.prose.get(writer, ProseCounts()), one])
        total.citations += counts.citations or 0
        if counts.dead_citations is None:
            total.without_citations.append(report.ticker)
        total.dead_citations += counts.dead_citations or 0
        total.figures += figure_citations(report, chunk_text)
        total.figure_texts += figure_texts(report)
        bare, sentences = unchecked_sentences(report)
        total.unchecked += len(bare)
        total.sentences += sentences
    return total


def _of(part: int, whole: int) -> str:
    return f"{part} of {whole} ({part / whole:.1%})" if whole else "not counted"


def describe(s: GroundingScore, grades: Optional[QuoteGrades] = None) -> List[str]:
    lines = [f"{len(s.tickers)} report(s): {', '.join(s.tickers)}", "", "What the models wrote, before any repair:",
             f"  invented             {_of(s.invented, s.written)}"]
    for agent in EVIDENCE_AGENTS:
        e = s.evidence.get(agent)
        lines.append(f"  {agent:<20} " + ("not counted" if e is None else
                     f"claims dropped {_of(e.claims_dropped, e.claims)}; quotes not in the filing "
                     f"{_of(e.quotes_not_in_filing, e.quotes)}, off topic {_of(e.quotes_off_topic, e.quotes)}"))
    for writer in WRITERS:
        p = s.prose.get(writer)
        lines.append(f"  {writer:<20} " + ("not counted" if p is None else
                     f"sentences removed {_of(p.removed, p.sentences)}: invented figure {p.invented_figures}, unknown slot "
                     f"{p.unknown_slots}, right figure typed by hand {p.known_figures}, baseless date or year "
                     f"{p.baseless_claims}, other {p.other}; lost after the repair {p.lost}"))
    unprinted = [f.fact_id for f in s.figures if not f.printed]
    checked = sum(t.checked for t in s.figure_texts)
    lines += ["", "What reached the reader:",
              f"  dead citations       {s.dead_citations} of {s.citations}  "
              f"{'PASS' if not s.dead_citations and not s.without_citations else 'FAIL'} (needs 0)"
              + (f"; no citations built for {', '.join(s.without_citations)}" if s.without_citations else ""),
              f"  figures printed in the table they cite  {_of(len(s.figures) - len(unprinted), len(s.figures))}"
              + (f"; not found: {', '.join(unprinted)}" if unprinted else ""),
              f"  texts with a figure the older check reads  {_of(checked, len(s.figure_texts))}",
              f"  report sentences no check looks at  {_of(s.unchecked, s.sentences)}"]
    if grades is not None:
        lines.append(f"  kept quotes that support their claim  {describe_grades(grades)}")
    return lines


def describe_grades(g: QuoteGrades) -> str:
    if g.waiting:
        return f"{g.waiting} quote(s) still to grade"
    if g.share is None:
        return "nothing to grade"
    graded = g.supports + g.fails + g.unclear
    return (f"{_of(g.supports, graded)}, {g.unclear} unclear  {'PASS' if g.share >= SUPPORT_MARK else 'FAIL'} "
            f"(needs {SUPPORT_MARK:.0%})")


def to_baseline(s: GroundingScore, grades: QuoteGrades) -> Dict[str, Any]:
    return {
        "companies": s.tickers,
        "invented": {"count": s.invented, "of": s.written},
        "evidence": {agent: counts.model_dump() for agent, counts in s.evidence.items()},
        "prose": {writer: counts.model_dump() for writer, counts in s.prose.items()},
        "citations": {"shown": s.citations, "dead": s.dead_citations},
        "figures_printed": {"count": sum(f.printed for f in s.figures), "of": len(s.figures)},
        "figure_texts": {"checked": sum(t.checked for t in s.figure_texts), "of": len(s.figure_texts)},
        "unchecked_sentences": {"count": s.unchecked, "of": s.sentences},
        "quotes": {"supports": grades.supports, "fails": grades.fails, "unclear": grades.unclear},
    }


def rates(baseline: Mapping[str, Any]) -> Dict[str, float]:
    """The rates of one baseline group that may not get worse, by name."""
    found = {"invented": share(baseline["invented"]["count"], baseline["invented"]["of"])}
    for agent, e in baseline["evidence"].items():
        found[f"{agent} claims dropped"] = share(e["claims_dropped"], e["claims"])
    for writer, p in baseline["prose"].items():
        counts = ProseCounts(**p)
        found[f"{writer} sentences removed"] = share(counts.removed, counts.sentences)
    printed, quotes = baseline["figures_printed"], baseline["quotes"]
    graded = quotes["supports"] + quotes["fails"] + quotes["unclear"]
    found["dead citations"] = share(baseline["citations"]["dead"], baseline["citations"]["shown"])
    found["cited figures not in their table"] = share(printed["of"] - printed["count"], printed["of"])
    found["sentences no check looks at"] = share(baseline["unchecked_sentences"]["count"], baseline["unchecked_sentences"]["of"])
    if not baseline.get("ungraded"):  # a half-graded sheet has no share yet
        found["quotes that do not support their claim"] = share(graded - quotes["supports"], graded)
    return {name: rate for name, rate in found.items() if rate is not None}


def worse_than(now: Mapping[str, Any], before: Mapping[str, Any]) -> List[str]:
    """Every rate that rose since the baseline. With one report per company a small rise can be chance."""
    old, new = rates(before), rates(now)
    return [f"{name}: {old[name]:.1%} -> {new[name]:.1%}" for name in old if name in new and new[name] > old[name]]
