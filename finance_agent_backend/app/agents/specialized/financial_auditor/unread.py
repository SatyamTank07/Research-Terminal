"""Words about figures the audit does not have.

A line that is unknown was not read by us; the company may well report it. So the model is told which lines to leave out,
a sentence that speaks of one anyway (or says the company did not disclose something, which nothing here can show) is
removed, and code writes the one sentence that names what could not be read.
"""

import re
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

from app.agents.shared.facts import SLOT, Fact, FactList, period_id, split_sentences
from app.agents.specialized.financial_auditor.context.extract import (
    DEBT_FIELDS,
    REQUIRED_ANNUAL_FIELDS,
    REQUIRED_BALANCE_FIELDS,
    ExtractionResult,
)
from app.agents.specialized.financial_auditor.context.gaps import NOT_REPORTED, gap_status
from app.agents.specialized.financial_auditor.modules.balance_sheet_strength import BalanceSheetResult


class Line(NamedTuple):
    """A line the summary speaks of: its name, the facts that state it (any one is enough) and how prose words it."""

    name: str
    facts: Tuple[str, ...]
    words: re.Pattern


def _line(name: str, facts: Tuple[str, ...], words: str) -> Line:
    return Line(name, facts, re.compile(words, re.IGNORECASE))


LINES: Tuple[Line, ...] = (
    _line("gross profit and margin", ("gross_profit", "gross_margin"), r"\bgross (?:profit|margin)\b"),
    _line("operating expenses", ("operating_expenses",), r"\boperating expenses?\b|\bopex\b"),
    _line("operating income and margin", ("operating_income",), r"(?<!non-)(?<!non )\boperating (?:income|profit|margin)\b"),
    _line("net income", ("net_income",), r"\bnet (?:income|earnings|margin)\b"),
    _line("operating cash flow", ("operating_cash_flow",), r"\boperating cash flows?\b|\bcash flows? from operat|\bOCF\b"),
    _line("capital expenditures", ("capex",), r"\bcapital expenditures?\b|\bcapex\b"),
    _line("free cash flow", ("free_cash_flow",), r"\bfree cash flows?\b|\bFCF\b"),
    _line("working-capital days", ("dso", "dio", "dpo", "cash_conversion_cycle"),
          r"\bworking[- ]capital days\b|\bcash conversion cycle\b|\bdays (?:sales|inventory|payables?) outstanding\b"),
    _line("liquid cash", ("liquid_cash",), r"\bliquid cash\b"),
    _line("total debt", ("total_debt",), r"\btotal debt\b"),
    _line("net debt", ("net_debt", "net_cash"), r"\bnet (?:debt|cash)\b(?! (?:flows?|provided|used|generated))"),
    _line("current ratio", ("current_ratio",), r"\bcurrent ratio\b"),
    _line("stockholders' equity", ("stockholders_equity",), r"\b(?:stock|share)holders.{0,2} equity\b"),
    _line("ROIC", ("roic", "roic_gross_capital"), r"\bROIC\b|\breturn on invested capital\b"),
    _line("ROE", ("roe",), r"\bROE\b|\breturn on equity\b"),
    _line("share count", ("diluted_shares", "period_end_shares"), r"\bshare count\b|\bdiluted shares\b"),
)
# Says that the company kept something back. The audit only knows what it could not read.
_BLAMES_THE_FILER = re.compile(
    r"(?:\bnot|n't|\bnever)\s+(?:been\s+|\w+ly\s+)*(?:disclosed?|provided?|available|report(?:ed)?|stated?|specif(?:y|ied)|given"
    r"|present(?:ed)?)\b|\b(?:undisclosed|unavailable|unreported)\b|\b(?:no|lack of|absence of) (?:disclosures?|data|information)\b",
    re.IGNORECASE,
)
_LEFT_OUT = ("marketable_securities", "noncontrolling_interests")  # the figures that need them are stated without them
_BOLD_LABEL = re.compile(r"^(\*\*[^*]+\*\*)\s*")


def unknown_lines(facts: FactList, fiscal_year: int) -> List[Line]:
    """The lines of `LINES` with no figure for the audited year, whatever the reason."""
    return [line for line in LINES if not any(period_id(fact, fiscal_year) in facts for fact in line.facts)]


def speaks_of_the_unknown(sentence: str, facts: FactList, unknown: Sequence[Line]) -> bool:
    """The sentence blames the filer for a missing figure, or names an unknown line without a figure that states it
    (another year's). A one-off names the line it affects, which says nothing about that line's own figure."""
    if _BLAMES_THE_FILER.search(SLOT.sub(" ", sentence)):
        return True
    cited = [fact for fact in (facts.get(fact_id) for _, fact_id, _ in SLOT.findall(sentence))
             if isinstance(fact, Fact) and not fact.id.startswith("one_off_")]
    prose = SLOT.sub(" ", sentence)
    return any(line.words.search(prose) and not any(line.words.search(fact.label) for fact in cited) for line in unknown)


def drop_sentences(text: str, refused: Callable[[str], bool]) -> Tuple[str, int]:
    """The text without its refused sentences, and how many there were. A paragraph's bold label moves to the next kept
    sentence; a paragraph with none left goes."""
    lines, dropped = [], 0
    for line in text.split("\n"):
        label = _BOLD_LABEL.match(line)
        sentences = [s for s in split_sentences(line[label.end():] if label else line) if s.strip()]
        kept = [s for s in sentences if not refused(s)]
        dropped += len(sentences) - len(kept)
        if kept or not sentences:
            lines.append(" ".join(([label.group(1)] if label else []) + kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip(), dropped


def name_unread(extraction: ExtractionResult, balance: BalanceSheetResult) -> Optional[str]:
    """The paragraph that names each line of the filing that could not be read, with its years, and what liquid cash and
    the equity value leave out; None when every line was read. A line the filing does not print is not named."""
    years: Dict[str, Set[str]] = {}
    for entry in extraction.missing_fields:
        year, _, line = entry.partition(".")
        name = line.removeprefix("balance_sheet.").split(" ")[0]
        status = gap_status(extraction.field_provenance, int(year.removeprefix("FY")), name)
        expected = name in (*REQUIRED_ANNUAL_FIELDS, *REQUIRED_BALANCE_FIELDS, "share_count")
        if name in _LEFT_OUT or status == NOT_REPORTED or (status == "not found" and not expected):
            continue
        if name in DEBT_FIELDS and balance.total_debt is not None:
            name = "the split of total debt into short and long term"
        years.setdefault(name.replace("_", " "), set()).add(year)
    said = []
    if years:
        listed = [f"{name} ({', '.join(sorted(found))})" for name, found in years.items()]
        words = listed[0] if len(listed) == 1 else f"{', '.join(listed[:-1])} and {listed[-1]}"
        said.append(f"We could not read or confirm these lines in the filing: {words}. Nothing is stated about them or about "
                    "figures that need them; this does not mean that the company does not report them.")
    if balance.uncounted_securities and balance.total_liquid_cash is not None:
        said.append("Liquid cash and any net debt figure leave out investments not read as marketable: "
                    f"{', '.join(part.label for part in balance.uncounted_securities)}.")
    if balance.unread_noncontrolling_interests:
        said.append("Noncontrolling interests could not be read or confirmed.")
    return f"**Not Read** {' '.join(said)}" if said else None


__all__ = ["LINES", "Line", "drop_sentences", "name_unread", "speaks_of_the_unknown", "unknown_lines"]
