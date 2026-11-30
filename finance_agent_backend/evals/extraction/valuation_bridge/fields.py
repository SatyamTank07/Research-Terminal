"""Valuation-bridge fields: the balances that take enterprise value to equity value per share."""

from typing import List, Optional, Tuple

from evals.extraction.field import FactLookup, FieldKind, SecAnswer, SecFact, XbrlField


def _total_debt(fact: FactLookup) -> Optional[SecAnswer]:
    """Borrowings due within a year plus borrowings due later; finance and operating leases are left out.

    Due within a year: `DebtCurrent` when filed, else commercial paper + short-term borrowings + the current
    part of long-term debt. Due later: `LongTermDebtNoncurrent` when filed, else `LongTermDebt` less its
    current part when that is filed, else `LongTermDebt` alone (TSLA files only the later part under it).
    """
    terms: List[Tuple[int, SecFact]] = []

    def add(tag: str, sign: int = 1) -> bool:
        found = fact(tag)
        if found is not None:
            terms.append((sign, found))
        return found is not None

    if not add("DebtCurrent"):
        for tag in ("CommercialPaper", "ShortTermBorrowings", "LongTermDebtCurrent"):
            add(tag)
    if not add("LongTermDebtNoncurrent") and add("LongTermDebt"):
        # `LongTermDebt` includes its current part when the filer also tags that part separately.
        add("LongTermDebtCurrent", sign=-1)
    if not terms:
        return None
    return SecAnswer(value=sum(sign * f.value for sign, f in terms), terms=tuple(terms))


TOTAL_DEBT = XbrlField(
    name="total_debt",
    kind=FieldKind.POINT_IN_TIME,
    definition=(
        "Borrowings at the fiscal year-end: commercial paper, short-term borrowings and long-term debt "
        "(current and noncurrent parts). Finance and operating leases are not debt."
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

FIELDS = (TOTAL_DEBT, CASH_AND_EQUIVALENTS)
