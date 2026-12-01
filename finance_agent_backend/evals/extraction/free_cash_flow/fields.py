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

PRETAX_INCOME = XbrlField(
    name="pretax_income",
    kind=FieldKind.PERIOD,
    # The printed line first; a filer that reports equity-method income below the tax line, net of tax (AMZN),
    # tags its pretax line as "before equity-method investments". The Domestic / Foreign tags are only a split.
    tags=(
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ),
    definition=(
        "Income (loss) before income taxes for the fiscal year, as printed directly above the tax line: "
        "the profit the reported tax expense is charged on."
    ),
)

INCOME_TAX_EXPENSE = XbrlField(
    name="income_tax_expense",
    kind=FieldKind.PERIOD,
    # Current + deferred; not the cash paid (IncomeTaxesPaidNet) nor the current part alone.
    tags=("IncomeTaxExpenseBenefit",),
    definition=(
        "Income tax expense (benefit) for the fiscal year, as reported on the income statement (current + deferred): "
        "expense positive, benefit negative."
    ),
)

FIELDS = (REVENUE, OPERATING_INCOME, PRETAX_INCOME, INCOME_TAX_EXPENSE)
