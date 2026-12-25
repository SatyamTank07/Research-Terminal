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
    """A line the summary speaks of: its name, the facts that state it (any one is enough), how prose words it, and for
    a ratio the facts it is computed from."""

    name: str
    facts: Tuple[str, ...]
    words: re.Pattern
    computed_from: Tuple[str, ...] = ()


def _line(name: str, facts: Tuple[str, ...], words: str, computed_from: Tuple[str, ...] = ()) -> Line:
    return Line(name, facts, re.compile(words, re.IGNORECASE), computed_from)


# Debt spoken of without its name: "carries no debt", "debt-free", "modest borrowings", "leverage is low".
_DEBT_WORDS = (r"\btotal debt\b|\b(?:short|long)-term (?:debt|borrowings?)\b|\bdebt[- ]free\b|\bborrowings\b|\bindebtedness\b"
               r"|\b(?:no|zero|little|low|minimal|modest|moderate|high|heavy|significant|substantial)(?: \w+)? debt\b"
               r"|\bdebt (?:load|burden|levels?|position)\b"
               r"|(?<!operating )\bleverage\b(?! (?:its|their|our|the|this|existing)\b)")


LINES: Tuple[Line, ...] = (
    _line("gross profit and margin", ("gross_profit", "gross_margin"), r"\bgross (?:profit|margin)\b"),
    _line("operating expenses", ("operating_expenses",), r"\boperating expenses?\b|\bopex\b"),
    _line("operating income and margin", ("operating_income",), r"(?<!non-)(?<!non )\boperating (?:income|profit|margin)\b"),
    _line("net income", ("net_income",), r"\bnet (?:income|earnings|margin)\b"),
    _line("operating cash flow", ("operating_cash_flow",), r"\boperating cash flows?\b|\bcash flows? from operat|\bOCF\b"),
    _line("capital expenditures", ("capex",), r"\bcapital (?:expenditures?|spending)\b|\bcapex\b"),
    _line("free cash flow", ("free_cash_flow",), r"(?<!unlevered )\bfree cash flows?\b|\bFCF\b"),
    _line("working-capital days", ("dso", "dio", "dpo", "cash_conversion_cycle"),
          r"\bworking[- ]capital days\b|\bcash conversion cycle\b|\bdays (?:sales|inventory|payables?) outstanding\b"),
    _line("liquid cash", ("liquid_cash",), r"\bliquid cash\b"),
    _line("total debt", ("total_debt",), _DEBT_WORDS),
    _line("net debt", ("net_debt", "net_cash"), r"\bnet (?:debt|cash)\b(?! (?:flows?|provided|used|generated|from)\b)"),
    _line("current ratio", ("current_ratio",), r"\bcurrent ratio\b"),
    _line("stockholders' equity", ("stockholders_equity",), r"\b(?:stock|share)holders.{0,2} equity\b"),
    _line("ROIC", ("roic", "roic_gross_capital"), r"\bROIC\b|\breturn on invested capital\b",
          ("operating_income", "stockholders_equity", "total_debt", "liquid_cash")),
    _line("ROE", ("roe",), r"\bROE\b|\breturn on equity\b", ("net_income", "stockholders_equity")),
    _line("share count", ("diluted_shares", "period_end_shares"), r"\bshare count\b|\bdiluted shares\b"),
)
# Says that the company kept something back. The audit only knows what it could not read.
_BLAMES_THE_FILER = re.compile(
    r"(?:\bnot|n't|\bnever)\s+(?:been\s+|\w+ly\s+)*(?:disclosed?|provided?|available(?! (?:for|to)\b)|report(?:ed)?|stated?"
    r"|specif(?:y|ied)|given|presented)\b|\b(?:undisclosed|unavailable|unreported)\b"
    r"|\b(?:no|lack of|absence of) (?:disclosures?|data(?![- ]quality)|information)\b",
    re.IGNORECASE,
)
# Says that we could not read a line, which is true of an unknown one.
_SAYS_UNREAD = re.compile(r"\bunknown\b|\bunconfirmed\b|\b(?:could not|cannot|not) be (?:read|confirmed)\b"
                          r"|\b(?:lack|absence) of (?:a )?confirmed\b|\binability to (?:read|confirm)\b", re.IGNORECASE)
_LEFT_OUT = ("marketable_securities", "noncontrolling_interests")  # the figures that need them are stated without them
_BOLD_LABEL = re.compile(r"^(\*\*[^*]+\*\*)\s*")


def unknown_lines(facts: FactList, fiscal_year: int) -> List[Line]:
    """The lines of `LINES` with no figure for the audited year. A ratio whose own figures are all known has none because
    it means nothing (a return on negative equity), not because something was not read."""
    def known(*names: str) -> List[bool]:
        return [period_id(name, fiscal_year) in facts for name in names]

    return [line for line in LINES if not any(known(*line.facts))
            and not (line.computed_from and all(known(*line.computed_from)))]


def _names_unknown(sentence: str, facts: FactList, unknown: Sequence[Line]) -> bool:
    """An unknown line is named without a figure that states it (another year's). A one-off names the line it affects,
    which says nothing about that line's own figure."""
    cited = [fact for fact in (facts.get(fact_id) for _, fact_id, _ in SLOT.findall(sentence))
             if isinstance(fact, Fact) and not fact.id.startswith("one_off_")]
    prose = SLOT.sub(" ", sentence)
    return any(line.words.search(prose) and not any(line.words.search(fact.label) for fact in cited) for line in unknown)


def speaks_of_the_unknown(sentence: str, facts: FactList, unknown: Sequence[Line]) -> bool:
    """The sentence blames the filer for a missing figure, or names an unknown line."""
    return bool(_BLAMES_THE_FILER.search(SLOT.sub(" ", sentence))) or _names_unknown(sentence, facts, unknown)


def misstates_the_audit(sentence: str, facts: FactList, unknown: Sequence[Line]) -> bool:
    """The same for prose about more than the audit: the filer may be said to keep back something that is no line of the
    statements (guidance), and an unknown line may be called unknown (a valuation warning)."""
    prose = SLOT.sub(" ", sentence)
    if _BLAMES_THE_FILER.search(prose) and any(line.words.search(prose) for line in LINES):
        return True
    return not _SAYS_UNREAD.search(prose) and _names_unknown(sentence, facts, unknown)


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


__all__ = ["LINES", "Line", "drop_sentences", "misstates_the_audit", "name_unread", "speaks_of_the_unknown", "unknown_lines"]
