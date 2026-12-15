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
    definition=(
        "Total revenue for the fiscal year, the top revenue line of the income statement (S-X 5-03 caption 1): "
        "membership fees, alliance revenue and royalties in; equity-affiliate, interest and other income out."
    ),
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

DEPRECIATION_AMORTIZATION = XbrlField(
    name="depreciation_amortization",
    kind=FieldKind.PERIOD,
    # Total D&A only. `Depreciation` (PP&E alone) is narrower, so a filer that tags no total (TSLA files its
    # "depreciation, amortization and impairment" line under its own tag) is NO KEY rather than a false FAIL.
    tags=(
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization",
    ),
    definition=(
        "Total depreciation and amortization of PP&E and intangibles for the fiscal year, as added back in operating "
        "cash flow (two lines summed): not PP&E depreciation alone, not contract-cost or debt-cost amortization."
    ),
)

CAPITAL_EXPENDITURES = XbrlField(
    name="capital_expenditures",
    kind=FieldKind.PERIOD,
    # PP&E purchases, else the "productive assets" line that also covers intangibles (AMZN, NVDA). Left out:
    # asset-sale proceeds, finance-lease principal payments and CapEx incurred but not yet paid.
    tags=("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"),
    definition=(
        "Gross capital expenditures for the fiscal year: cash paid for property and equipment (with intangibles "
        "when printed in the same line, and equipment leased to others by a consolidated finance arm) in investing "
        "cash flow, as a positive number, before asset-sale proceeds."
    ),
)

OPERATING_CASH_FLOW = XbrlField(
    name="operating_cash_flow",
    kind=FieldKind.PERIOD,
    # The printed total; continuing operations alone only when the total is not tagged.
    tags=("NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    definition=(
        "Net cash provided by (used in) operating activities for the fiscal year, as printed on the cash-flow "
        "statement (the continuing-operations subtotal when discontinued operations are printed apart): signed as "
        "reported, negative when the business burns cash."
    ),
)

STOCK_BASED_COMPENSATION = XbrlField(
    name="stock_based_compensation",
    kind=FieldKind.PERIOD,
    # The operating cash-flow add-back first; the footnote expense can differ by SBC capitalized into assets.
    # Tax withheld on vested shares (financing cash flow) is left out.
    tags=("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
    definition=(
        "Stock-based compensation for the fiscal year, as added back in operating cash flow (a non-cash expense "
        "already deducted in operating income), as a positive number; the expense from the notes when no add-back "
        "line is printed."
    ),
)

FIELDS = (
    REVENUE, OPERATING_INCOME, PRETAX_INCOME, INCOME_TAX_EXPENSE, DEPRECIATION_AMORTIZATION, CAPITAL_EXPENDITURES,
    OPERATING_CASH_FLOW, STOCK_BASED_COMPENSATION,
)
