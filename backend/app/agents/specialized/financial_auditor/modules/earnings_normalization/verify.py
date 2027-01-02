"""Screens the auditor's proposed one-off adjustments: the amount must be printed in a table the judge was shown,
and only discrete, non-recurring items are accepted.

Which way an accepted item moved profit and where it sits are decided here from the filing, never taken from the judge.
Direction: the filing's calculation links, then the tag's name with its sign, then the words of the printed row. With no
answer, or when tag and row contradict each other, the item is not used, because a wrong sign doubles the error.
Place: the calculation links, then the usual place of that kind of item, else it stays unknown and only net income is
corrected.
"""

import re
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from app.agents.specialized.financial_auditor.context.audit_inputs import AnnualFinancialInput
from app.agents.specialized.financial_auditor.context.tagged.backup import is_nonoperating
from app.agents.specialized.financial_auditor.context.tagged.roles import local
from app.agents.specialized.financial_auditor.modules.earnings_normalization.gather import (
    OPERATING_INCOME,
    FilingEvidence,
    Path,
    PrintedRow,
    TaggedAmount,
    find_evidence,
    is_profit_line,
)
from app.agents.specialized.financial_auditor.modules.statement_integrity import citation_rejection
from app.agents.specialized.financial_auditor.modules.earnings_normalization.schema import NormalizationAdjustment, Place
from app.agents.specialized.financial_auditor.modules.earnings_normalization.thresholds import SUBTOTAL_MATCH_TOLERANCE_RATIO
from app.services.statement_tree import FilingTree

_AGGREGATE_LINE_LABEL = re.compile(
    r"non[- ]?operating|non[- ]?core income|other income|other \(expense\)|interest (and other )?income|"
    r"total other|income dependence"
)
_RECURRING_COST_LABEL = re.compile(
    r"research and development|selling, general|general and administrative|stock[- ]based|share[- ]based"
)
_TAX_LABEL = re.compile(r"\btax(?:es)?\b")
_DISCRETE_TAX_EVENT = re.compile(
    r"valuation[- ]allowance|remeasure|re-measure|settlement|tax (?:act|reform|law)|tax cuts|tcja|enact|"
    r"repatriat|transition tax|one[- ]time|discrete|intra[- ]entity|ip transfer|uncertain tax|statute"
)


def screen_cited_adjustments(
    adjustments: Optional[List[NormalizationAdjustment]],
    pool: Mapping[str, str],
) -> Tuple[List[NormalizationAdjustment], List[Dict[str, Any]]]:
    """Adjustments whose amount is printed in the table they cite; the rest are rejected with the reason."""
    accepted: List[NormalizationAdjustment] = []
    rejected: List[Dict[str, Any]] = []
    for adj in adjustments or []:
        reason = citation_rejection(adj.amount, adj.source_chunk_id, pool)
        if reason:
            rejected.append({**adj.model_dump(), "rejection": reason})
        else:
            accepted.append(adj)
    return accepted, rejected


def screen_normalization_adjustments(
    annual_financials: List[AnnualFinancialInput],
    adjustments: Optional[List[NormalizationAdjustment]],
) -> Dict[str, List[Any]]:
    """
    Deterministically rejects normalization items that are not discrete non-recurring disclosures:
    out-of-window years, aggregate non-operating subtotals (already measured by the
    NON_CORE_INCOME_DEPENDENCE screen), recurring operating costs and the recurring income tax
    provision (only discrete tax events such as valuation-allowance releases qualify).
    """
    inputs = {f.fiscal_year: f for f in annual_financials}
    accepted: List[NormalizationAdjustment] = []
    rejected: List[Dict[str, Any]] = []
    for adj in adjustments or []:
        reason = None
        f = inputs.get(adj.fiscal_year)
        label = "" if adj.listed else adj.label.lower()  # a listed amount is known by its tag, not by its words or its size
        tax_provision = abs(f.income_tax_expense) if f is not None and f.income_tax_expense else None
        if f is None:
            reason = f"FY{adj.fiscal_year} is outside the audited window {sorted(inputs)}"
        elif _AGGREGATE_LINE_LABEL.search(label):
            reason = "aggregate non-operating line; measured deterministically by NON_CORE_INCOME_DEPENDENCE"
        elif _RECURRING_COST_LABEL.search(label):
            reason = "recurring operating cost; not a non-recurring item"
        elif _TAX_LABEL.search(label) and not _DISCRETE_TAX_EVENT.search(f"{label} {(adj.rationale or '').lower()}"):
            reason = (
                "recurring income tax provision; only discrete tax events (valuation-allowance release, "
                "remeasurement, settlement, tax-law change) qualify, and the effective tax rate is measured separately"
            )
        elif not adj.listed and tax_provision and abs(adj.amount - tax_provision) <= SUBTOTAL_MATCH_TOLERANCE_RATIO * tax_provision:
            reason = "amount equals the full income tax provision, a recurring expense"
        elif not adj.listed and f.pretax_income is not None and f.operating_income is not None:
            non_op = f.pretax_income - f.operating_income
            if non_op and abs(adj.amount - abs(non_op)) <= SUBTOTAL_MATCH_TOLERANCE_RATIO * abs(non_op):
                reason = "amount equals the aggregate non-operating income subtotal"
        if reason:
            rejected.append({**adj.model_dump(), "rejection": reason})
        else:
            accepted.append(adj)
    return {"accepted": accepted, "rejected": rejected}


# ----------------------------------------------------------------------
# Direction: did the item raise or lower profit?
# ----------------------------------------------------------------------
RAISED, LOWERED = 1, -1
_GAIN, _LOSS = r"(?:gains?|income|earnings|profits?)", r"(?:loss(?:es)?|expenses?|charges?|costs?)"
# Amounts that are no event of the year's profit, or whose name says nothing about the sign: other comprehensive income
# (also currency translation and unrealized gains on securities available for sale), minority shares, pension cost and
# plan assets, amortization, reversals, reserves, cash paid or received, tax rate tables, hedges.
_NO_SIGN = re.compile(
    r"comprehensive|translation|unrealized.*available for sale|plan assets|amortization|noncontrolling|"
    r"non controlling|minority|periodic|pension|defined benefit|actuarial|hedg|revers|recover|reserve|accru|"
    r"payment|\bpaid\b|proceeds|increase decrease|tax effect|reconciliation|deductible|capitalized"
)
_TAX_COST = re.compile(r"expenses? \(?benefits?\)?")
_GAIN_FIRST, _LOSS_FIRST = re.compile(rf"\b{_GAIN} {_LOSS}\b"), re.compile(rf"\b{_LOSS} {_GAIN}\b")
_ANY_GAIN = re.compile(rf"\b{_GAIN}\b")
_ANY_LOSS = re.compile(rf"\b{_LOSS}\b|\bimpairments?\b|\bwrite ?(?:downs?|offs?)\b|\brestructuring\b|"
                       r"\bchange in amount of contingent consideration liability\b")  # more owed for a business bought
_BRACKETED_GAIN, _BRACKETED_LOSS = re.compile(rf"\({_GAIN}\)"), re.compile(rf"\({_LOSS}\)")


def _words(text: str) -> str:
    """A tag's name or a row's label as lower-case words; brackets stay, they carry a row's sign convention."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return " ".join(re.sub(r"[^a-z()]+", " ", spaced.lower()).split())


def _sign_of_words(words: str) -> Optional[int]:
    """What a positive amount under this name did to profit."""
    words = re.sub(r"\bincome tax(?:es)?\b", "tax", words)
    if _NO_SIGN.search(words):
        return None
    if _GAIN_FIRST.search(words):
        return RAISED
    if _TAX_COST.search(words) or _LOSS_FIRST.search(words):
        return LOWERED
    gain, loss = bool(_ANY_GAIN.search(words)), bool(_ANY_LOSS.search(words))
    return None if gain == loss else RAISED if gain else LOWERED


def _sign_of_row(row: PrintedRow) -> Optional[int]:
    """"(Gain) loss" and "gain (loss)" say what a bracket means. On a row that names only one of the two a bracket may
    also be a reversal or a cash flow's "taken off", so it gives no answer."""
    words = _words(row.label)
    if _NO_SIGN.search(words):
        return None
    bracketed_gain, bracketed_loss = _BRACKETED_GAIN.search(words), _BRACKETED_LOSS.search(words)
    if bracketed_gain and not bracketed_loss and _ANY_LOSS.search(words):
        return RAISED if row.bracketed else LOWERED
    if bracketed_loss and not bracketed_gain and _ANY_GAIN.search(_BRACKETED_LOSS.sub(" ", words)):
        return LOWERED if row.bracketed else RAISED
    return None if row.bracketed else _sign_of_words(words.replace("(", "").replace(")", ""))


_TOLD_GAIN = re.compile(r"\b(?:gains?|(?:tax|net|a) benefits?|(?:income|earnings)(?! tax))\b")
_TOLD_LOSS = re.compile(r"\b(?:loss(?:es)?|charges?|expenses?|impairments?|write ?-?(?:downs?|offs?)|(?:costs?)(?! (?:of|method)))\b")
_TOLD_REVERSED = re.compile(r"\brevers(?:ed|es|ing|als?)\b")
_WORDS_NEAR = 7


def _sign_of_phrase(before: str, after: str) -> Optional[int]:
    """"recognized a gain of $5 million" or "$5 million related to the impairment of": the nearest word before the
    amount, else the first one after it. Gain and loss in one breath say nothing; a cost that is reversed is a gain."""
    near = " ".join(before.lower().split()[-_WORDS_NEAR:])
    if not any(words.search(near) for words in (_TOLD_GAIN, _TOLD_LOSS, _TOLD_REVERSED)):
        near = " ".join(after.lower().split()[:_WORDS_NEAR])
    gain, loss = bool(_TOLD_GAIN.search(near)), bool(_TOLD_LOSS.search(near))
    if _TOLD_REVERSED.search(near):
        return None if gain and loss else LOWERED if gain else RAISED
    return None if gain == loss else RAISED if gain else LOWERED


def _signs_told(evidence: FilingEvidence) -> Set[int]:
    return {sign for before, after in evidence.phrases if (sign := _sign_of_phrase(before, after)) is not None}


def _sign_of_tag(tagged: TaggedAmount) -> Optional[int]:
    """By the totals the amount is added into; by the tag's name when no link leads to a profit line."""
    linked = {RAISED if path[-1][1] > 0 else LOWERED for path in tagged.paths if is_profit_line(path[-1][0])}
    sign = _only(linked) if linked else _sign_of_words(_words(local(tagged.concept)))
    return sign if sign is None or tagged.positive else -sign


# A line of the table that explains the tax: a positive amount is more tax, unless the line is named after a relief.
_TAX_LINE = re.compile(r"^(?:effective )?(?:income )?tax (?:rate )?reconciliation\b")
_TAX_RELIEF = re.compile(r"\b(?:deductions?|credits?|exempt|holidays?|foreign derived|fdii)\b")


def _sign_of_tax_line(evidence: FilingEvidence) -> Optional[int]:
    """Only when the tag agrees with the printed bracket or sentence: filers differ in the sign they give a relief."""
    by_tag = set()
    for tagged in evidence.tagged:
        by_tag.add(RAISED if tagged.positive == bool(_TAX_RELIEF.search(_words(local(tagged.concept)))) else LOWERED)
    by_print = {RAISED if row.bracketed else LOWERED for row in evidence.rows} or _signs_told(evidence)
    return _only(by_tag | by_print) if by_print else None


def _is_tax_line(evidence: FilingEvidence) -> bool:
    return bool(evidence.tagged) and all(_TAX_LINE.search(_words(local(tagged.concept))) for tagged in evidence.tagged)


def _only(answers: Iterable[Any]) -> Any:
    """The one answer all agree on, else None."""
    distinct = set(answers)
    return distinct.pop() if len(distinct) == 1 else None


def _direction(evidence: FilingEvidence) -> Tuple[Optional[int], str]:
    """The sign and what gave it; without a sign, why there is none."""
    if _is_tax_line(evidence):
        sign = _sign_of_tax_line(evidence)
        printed = "its sentence" if evidence.phrases else "its line in the tax table"
        return sign, (f"the sign of {printed}" if sign and not evidence.phrases else f"the wording of {printed}" if sign else
                      f"its tag and {printed} do not agree on whether it raised or lowered profit")
    by_tag = {_sign_of_tag(tagged) for tagged in evidence.tagged}
    told = _signs_told(evidence)
    if len(told) > 1:
        return None, "its sentences disagree on whether it raised or lowered profit"
    by_row = _only(told) if evidence.phrases else _only(_sign_of_row(row) for row in evidence.rows)
    printed = "sentence" if evidence.phrases else "row"
    if by_tag - {None}:
        sign = _only(by_tag)
        if sign is None or by_row == -sign:
            return None, f"its tags and its printed {printed} disagree on whether it raised or lowered profit"
        return sign, "the filing's tag"
    return by_row, (f"the wording of its {printed}" if by_row else
                    f"neither its tag nor its {printed} says whether it raised or lowered profit")


def sign_by_tag(concept: str, positive: bool) -> Optional[int]:
    """What the tag's name and the sign of its value say, or None."""
    sign = _sign_of_words(_words(local(concept)))
    return sign if sign is None or positive else -sign


# ----------------------------------------------------------------------
# Place: inside operating income, below it, or already after tax?
# ----------------------------------------------------------------------
_TAX_TAG = re.compile(r"(?<!Before)IncomeTax|DeferredTax|TaxCutsAndJobsAct|ValuationAllowance")
_TAX_TOTAL = re.compile(r"^(?!IncomeLoss).*(?:IncomeTax(?:es)?(?:Expense|Benefit|Provision)|ProvisionForIncomeTax)")
_TAX_ROW = re.compile(r"\b(?:income|deferred) tax(?:es)?\b|\btax (?:benefit|expense|reform|act|law|settlement|valuation)")
_BEFORE_TAX = re.compile(r"\b(?:before|pre) ?(?:income )?tax(?:es)?\b")
_AFTER_TAX = re.compile(r"\bnet of (?:income )?tax(?:es)?\b|\bafter tax(?:es)?\b")
# The usual place by kind of item, first match wins. A sale of a business, a legal or a deal cost has no usual place.
_KINDS: Tuple[Tuple[str, "re.Pattern[str]", Place], ...] = (
    ("a debt redemption", re.compile(r"(?:extinguish|redemption|retirement|repurchase)\w* of (?:\w+ )?debt|"
                                     r"debt (?:extinguish|redemption|retirement|repurchase)"), "below_operating_income"),
    ("an investment", re.compile(r"\bequity (?:method|securities|investments?)\b|(?<!real estate )\binvestments?\b|"
                                 r"\b(?:debt|marketable|available for sale) securities\b"), "below_operating_income"),
    ("a business or asset sale", re.compile(r"held for sale|\bdispos|\bdivest|\bsales? of\b|\bsold\b|discontinued"),
     "place_unknown"),
    ("a restructuring", re.compile(r"\brestructuring\b"), "operating_income"),
    ("a write-down", re.compile(r"\bimpairments?\b|\bwrite ?(?:downs?|offs?)\b"), "operating_income"),
)


def _place_of_path(path: Path) -> Optional[Place]:
    """Where the chain of totals puts the amount. Reaching pre-tax income past no operating line proves nothing, and
    neither does a subtotal named after what comes later ("income before non-operating items")."""
    names = [local(total) for total, _ in path if "Before" not in total]
    if OPERATING_INCOME in names:
        return "operating_income"
    if any(_TAX_TOTAL.search(name) for name in names):
        return "net_income"
    return "below_operating_income" if any(is_nonoperating(name) for name in names) else None


def _after_tax(name: str, words: str) -> bool:
    if _AFTER_TAX.search(words):
        return True
    if _BEFORE_TAX.search(words):
        return False
    return bool(_TAX_TAG.search(name) if name else _TAX_ROW.search(words))


def _usual_place(words: str, operating_income_printed: bool) -> Tuple[Optional[Place], str]:
    for kind, pattern, place in _KINDS:
        if pattern.search(words):
            known = place != "place_unknown" and (place != "operating_income" or operating_income_printed)
            return (place if known else None), kind
    return None, ""


def _place(evidence: FilingEvidence) -> Tuple[Place, str]:
    """The place and the words that say how it was found."""
    named = [(local(tagged.concept), _words(local(tagged.concept))) for tagged in evidence.tagged]
    named = named or [("", _words(row.label).replace("(", "").replace(")", "")) for row in evidence.rows]
    if named and all(_after_tax(name, words) for name, words in named):
        return "net_income", "the amount is a tax item or already after tax"
    linked = {place for tagged in evidence.tagged for path in tagged.paths if (place := _place_of_path(path))}
    if linked:
        place = _only(linked)
        return (place, "place from the filing's own totals") if place else _unknown()
    place, kind = _only(_usual_place(words, evidence.prints_operating_income) for _, words in named) or (None, "")
    return (place, f"the usual place of {kind}") if place else _unknown()


def _unknown() -> Tuple[Place, str]:
    return "place_unknown", "its place could not be confirmed, so the operating margin stays as reported"


def decide_direction_and_place(
    adjustments: List[NormalizationAdjustment],
    tree: Optional[FilingTree],
    filing_year: int,
    pool: Mapping[str, str],
    operating_income_printed: bool = False,
) -> Tuple[List[NormalizationAdjustment], List[Dict[str, Any]]]:
    """The adjustments with direction and place as the filing shows them, and the ones it gives no direction for.
    `operating_income_printed` is only read for a filing without tags (`tree` is None)."""
    decided: List[NormalizationAdjustment] = []
    rejected: List[Dict[str, Any]] = []
    for adj in adjustments:
        evidence = find_evidence(adj, tree, filing_year, pool.get(adj.source_chunk_id or "", ""))
        if tree is None:
            evidence = replace(evidence, prints_operating_income=operating_income_printed)
        sign, source = _direction(evidence)
        if evidence.other_period_only:
            reason = f"the filing gives this amount for another period than FY{adj.fiscal_year}"
            rejected.append({**adj.model_dump(), "rejection": reason})
        elif sign is None:
            rejected.append({**adj.model_dump(), "rejection": source})
        else:
            place, found = _place(evidence)
            decided.append(adj.model_copy(update={
                "direction": "inflated_reported_earnings" if sign == RAISED else "depressed_reported_earnings",
                "affects": place,
                "basis": f"It {'raised' if sign == RAISED else 'lowered'} profit by {source}; {found}.",
            }))
    return decided, rejected
