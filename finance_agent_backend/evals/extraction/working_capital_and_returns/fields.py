"""Working-capital and returns fields: the SEC us-gaap tags each one is filed under."""

from evals.extraction.field import FieldKind, XbrlField

# Two net incomes, each matched to what it is compared with: returns on the parent's equity use the parent's
# share; accruals compare with operating cash flow, which holds 100% of the subsidiaries' cash.
NET_INCOME = XbrlField(
    name="net_income",
    kind=FieldKind.PERIOD,
    # Not `NetIncomeLossAvailableToCommonStockholdersBasic`: that is the EPS line, after preferred dividends.
    tags=("NetIncomeLoss",),
    definition=(
        "Net income (loss) attributable to the parent company's shareholders for the fiscal year, as reported "
        "on the income statement: after the noncontrolling interests' share."
    ),
)

NET_INCOME_TOTAL = XbrlField(
    name="net_income_total",
    kind=FieldKind.PERIOD,
    # A filer with no noncontrolling interests files only `NetIncomeLoss`: both net incomes are the same number.
    tags=("ProfitLoss", "NetIncomeLoss"),
    definition=(
        "Consolidated net income (loss) for the fiscal year, including the noncontrolling interests' share: "
        "the net income the cash-flow statement starts from."
    ),
)

# Receivables, inventory and payables give the working-capital days (DSO + DIO - DPO) the Forecaster turns into
# the yearly change in working capital, so each is the trade balance those days are meant to measure.
ACCOUNTS_RECEIVABLE = XbrlField(
    name="accounts_receivable",
    kind=FieldKind.POINT_IN_TIME,
    # Trade only: AAPL's separate vendor non-trade receivables (owed by its contract manufacturers) are left out.
    tags=("AccountsReceivableNetCurrent",),
    definition=(
        "Trade accounts receivable at the fiscal year-end, net of the allowance for credit losses, as on the "
        "balance sheet: what customers owe for sales made. Non-trade receivables are left out."
    ),
)

INVENTORIES = XbrlField(
    name="inventories",
    kind=FieldKind.POINT_IN_TIME,
    # A filer with no inventory tags none, so it is NO KEY rather than an assumed 0 (a custom tag would look
    # like inventory we invented).
    tags=("InventoryNet",),
    definition=(
        "Inventories at the fiscal year-end, net of obsolescence reserves, as on the balance sheet: raw "
        "materials, work in process and finished goods together."
    ),
)

ACCOUNTS_PAYABLE = XbrlField(
    name="accounts_payable",
    kind=FieldKind.POINT_IN_TIME,
    # The combined "accounts payable and accrued liabilities" line only when the filer prints nothing narrower;
    # the extraction reads that same line then.
    tags=("AccountsPayableCurrent", "AccountsPayableTradeCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent"),
    definition=(
        "Trade accounts payable at the fiscal year-end, as on the balance sheet: what the company owes its "
        "suppliers. Accrued liabilities are left out unless the filer prints them in one line with payables."
    ),
)

CURRENT_ASSETS = XbrlField(
    name="current_assets",
    kind=FieldKind.POINT_IN_TIME,
    tags=("AssetsCurrent",),
    definition="Total current assets at the fiscal year-end, as on the balance sheet.",
)

CURRENT_LIABILITIES = XbrlField(
    name="current_liabilities",
    kind=FieldKind.POINT_IN_TIME,
    tags=("LiabilitiesCurrent",),
    definition="Total current liabilities at the fiscal year-end, as on the balance sheet.",
)

TOTAL_ASSETS = XbrlField(
    name="total_assets",
    kind=FieldKind.POINT_IN_TIME,
    tags=("Assets",),
    definition="Total assets at the fiscal year-end, as on the balance sheet.",
)

STOCKHOLDERS_EQUITY = XbrlField(
    name="stockholders_equity",
    kind=FieldKind.POINT_IN_TIME,
    # The parent's equity, the denominator of ROE with `net_income`; noncontrolling interests are left out.
    tags=("StockholdersEquity",),
    definition=(
        "Total stockholders' equity attributable to the parent company at the fiscal year-end, as on the balance "
        "sheet: signed as reported (negative after buybacks larger than retained earnings)."
    ),
)

INTEREST_EXPENSE = XbrlField(
    name="interest_expense",
    kind=FieldKind.PERIOD,
    # Gross only: not net of interest income, not cash paid (InterestPaidNet), not the capitalized part.
    # A filer that tags none (AAPL folds it into other income) is NO KEY.
    tags=("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"),
    definition=(
        "Gross interest expense on debt for the fiscal year, as reported in the income statement or its "
        "other-income note: the cost of debt the valuation divides by average debt. Interest income is not netted; "
        "finance-lease interest is left out (leases are not debt)."
    ),
)

FIELDS = (
    NET_INCOME, NET_INCOME_TOTAL, ACCOUNTS_RECEIVABLE, INVENTORIES, ACCOUNTS_PAYABLE, CURRENT_ASSETS,
    CURRENT_LIABILITIES, TOTAL_ASSETS, STOCKHOLDERS_EQUITY, INTEREST_EXPENSE,
)
