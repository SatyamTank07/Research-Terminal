"""Free-cash-flow fields: the SEC us-gaap tags each one is filed under."""

from evals.extraction.field import FieldKind, XbrlField

REVENUE = XbrlField(
    name="revenue",
    kind=FieldKind.PERIOD,
    # ASC 606 tag first; NVDA files total revenue as `Revenues`.
    tags=(
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
    ),
    definition="Total revenue (net sales) for the fiscal year, as reported on the income statement.",
)

OPERATING_INCOME = XbrlField(
    name="operating_income",
    kind=FieldKind.PERIOD,
    # The consolidated line only; the Segment... tags hold per-segment profit.
    tags=("OperatingIncomeLoss",),
    definition=(
        "GAAP operating income (loss) for the fiscal year, as reported on the income statement: "
        "after one-off charges such as restructuring and impairments, before interest, other income and tax."
    ),
)

FIELDS = (REVENUE, OPERATING_INCOME)
