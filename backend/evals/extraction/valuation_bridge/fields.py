"""Valuation-bridge fields: the balances that take enterprise value to equity value per share."""

from typing import List, Optional, Tuple

from evals.extraction.field import FactLookup, FieldKind, SecAnswer, SecFact, XbrlField


class _Terms:
    """The signed SEC facts an answer adds up."""

    def __init__(self, fact: FactLookup):
        self._fact = fact
        self._terms: List[Tuple[int, SecFact]] = []

    def add(self, tag: str, sign: int = 1) -> bool:
        found = self._fact(tag)
        if found is not None:
            self._terms.append((sign, found))
        return found is not None

    def add_first(self, *tags: str) -> bool:
        """Adds the first of `tags` that has a fact."""
        return any(self.add(tag) for tag in tags)

    def answer(self) -> Optional[SecAnswer]:
        if not self._terms:
            return None
        return SecAnswer(value=sum(sign * f.value for sign, f in self._terms), terms=tuple(self._terms))


def _total_debt(fact: FactLookup) -> Optional[SecAnswer]:
    """Borrowings due within a year plus borrowings due later; finance and operating leases are left out.

    Due within a year: `DebtCurrent` when filed, else commercial paper + short-term borrowings (or other short-term
    borrowings) + the current part of long-term debt (or of long-term debt filed with its finance leases, less the
    lease part), an amount filed under two of those tags counted once. Due later:
    `LongTermDebtNoncurrent` when filed, else `LongTermDebt` less its current part when that is filed (TSLA files
    only the later part under it), else long-term debt filed with its finance leases less the finance-lease part,
    else long-term notes payable.
    """
    terms = _Terms(fact)
    current_part = "LongTermDebtCurrent"  # the tag the current part of long-term debt was filed under
    if not terms.add("DebtCurrent"):
        added: List[float] = []
        for tags in (("CommercialPaper",), ("ShortTermBorrowings", "OtherShortTermBorrowings"),
                     ("LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent")):
            tag, found = next(((t, fact(t)) for t in tags if fact(t) is not None), (None, None))
            if found is not None and found.value not in added:  # one amount filed under two tags
                terms.add(tag)
                added.append(found.value)
                if tag == "LongTermDebtAndCapitalLeaseObligationsCurrent":
                    current_part = tag
                    terms.add("FinanceLeaseLiabilityCurrent", sign=-1)
    if terms.add("LongTermDebtNoncurrent"):
        pass
    elif terms.add("LongTermDebt"):
        # `LongTermDebt` includes its current part when the filer also tags that part separately.
        terms.add(current_part, sign=-1)
    elif terms.add("LongTermDebtAndCapitalLeaseObligations"):
        terms.add("FinanceLeaseLiabilityNoncurrent", sign=-1)
    else:
        terms.add("LongTermNotesPayable")
    return terms.answer()


def _marketable_securities(fact: FactLookup) -> Optional[SecAnswer]:
    """Liquid investments the company can sell any day: the current part plus the non-current part.

    The available-for-sale total is not used (it also holds securities counted in cash equivalents), nor
    `LongTermInvestments` (filers put strategic stakes in other companies under it).
    """
    terms = _Terms(fact)
    terms.add_first("MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent")
    terms.add_first("MarketableSecuritiesNoncurrent", "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent")
    return terms.answer()


def _noncontrolling_interests(fact: FactLookup) -> Optional[SecAnswer]:
    """Outside owners' share of subsidiaries: noncontrolling interests in equity plus redeemable ones (mezzanine).

    A filer with outside owners has to tag them, so a filer that tags its equity but no noncontrolling
    interest (and no different equity total including them) has none: the answer is 0.
    """
    terms = _Terms(fact)
    terms.add("MinorityInterest")
    terms.add_first(
        "RedeemableNoncontrollingInterestEquityCarryingAmount",
        "TemporaryEquityCarryingAmountAttributableToNoncontrollingInterest",
        "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
    )
    answer = terms.answer()
    if answer is not None:
        return answer
    equity = fact("StockholdersEquity")
    equity_with_nci = fact("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
    if equity is None or (equity_with_nci is not None and equity_with_nci.value != equity.value):
        return None
    return SecAnswer(value=0.0, terms=(), note=f"no noncontrolling-interest tag; StockholdersEquity filed in {equity.accession}")


TOTAL_DEBT = XbrlField(
    name="total_debt",
    kind=FieldKind.POINT_IN_TIME,
    definition=(
        "Borrowings at the fiscal year-end: commercial paper, short-term borrowings and long-term debt "
        "(current and noncurrent parts), a consolidated finance arm's borrowings included. Finance and operating "
        "leases are not debt."
    ),
    recipe=_total_debt,
    our_keys=("short_term_debt", "long_term_debt"),
)

CASH_AND_EQUIVALENTS = XbrlField(
    name="cash_and_equivalents",
    kind=FieldKind.POINT_IN_TIME,
    # Some smaller filers tag the balance-sheet line only as `Cash`.
    tags=("CashAndCashEquivalentsAtCarryingValue", "Cash"),
    definition=(
        "Cash and cash equivalents (investments maturing within 3 months) at the fiscal year-end, as on the "
        "balance sheet. Restricted cash is left out: shareholders cannot use it. Longer-dated investments are "
        "marketable securities, a separate field."
    ),
)

MARKETABLE_SECURITIES = XbrlField(
    name="marketable_securities",
    kind=FieldKind.POINT_IN_TIME,
    definition=(
        "Marketable securities at the fiscal year-end, current and non-current: bonds and listed shares the "
        "company can sell any day. Long-term investments only when the notes show they are marketable; private "
        "and equity-method stakes are left out."
    ),
    recipe=_marketable_securities,
)

NONCONTROLLING_INTERESTS = XbrlField(
    name="noncontrolling_interests",
    kind=FieldKind.POINT_IN_TIME,
    definition=(
        "Outside owners' share of the company's subsidiaries at the fiscal year-end: noncontrolling interests "
        "in equity plus redeemable noncontrolling interests. A filer with no outside owners has 0."
    ),
    recipe=_noncontrolling_interests,
    # The Financial Auditor already adds redeemable (mezzanine) interests into `noncontrolling_interests`.
    absent_means_zero=True,
)

# The valuation divides by the larger of the two share counts, so a wrong value in either can move it.
WEIGHTED_DILUTED_SHARES = XbrlField(
    name="weighted_diluted_shares",
    kind=FieldKind.PERIOD,
    unit="shares",
    tags=("WeightedAverageNumberOfDilutedSharesOutstanding",),
    definition=(
        "Weighted-average diluted shares for the fiscal year, as used for diluted EPS: shares outstanding plus "
        "those options, restricted stock and convertibles would add."
    ),
)

PERIOD_END_SHARES_OUTSTANDING = XbrlField(
    name="period_end_shares_outstanding",
    kind=FieldKind.POINT_IN_TIME,
    unit="shares",
    tags=("CommonStockSharesOutstanding",),
    definition="Common shares outstanding on the fiscal year-end date, as stated on the balance sheet.",
)

FIELDS = (
    TOTAL_DEBT,
    CASH_AND_EQUIVALENTS,
    MARKETABLE_SECURITIES,
    NONCONTROLLING_INTERESTS,
    WEIGHTED_DILUTED_SHARES,
    PERIOD_END_SHARES_OUTSTANDING,
)
