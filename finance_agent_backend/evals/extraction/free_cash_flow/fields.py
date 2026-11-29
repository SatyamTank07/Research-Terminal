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

FIELDS = (REVENUE,)
