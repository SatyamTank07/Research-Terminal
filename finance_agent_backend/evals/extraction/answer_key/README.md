# The answer key: how it is built and the field rules

The extraction eval grades 24 fields per 10-K. This folder holds the reviewed key for the eval and dev filings, one
slice per filing (`<TICKER>_<FY>.json`, format in `../key_slice.py`). The holdout's key is built the same way by sealed
agents and kept out of git (`data/sealed/`). Both follow the rules below, so the two keys mean the same thing.
A sealed key may grade a few chosen fields only; the eval and dev key always holds all 24.

## Why the key is reviewed, not computed

The SEC publishes every number a company tagged. Our recipes pick the tag per field, and a recipe can pick the wrong
one for a filer: Walmart's contract-revenue tag leaves out membership income, Salesforce's D&A tag is narrower than its
cash-flow add-back, Chevron's current-debt tag is the amount before a reclassification. A key computed that way would
fail a right extraction and pass a wrong one. So every cell is read against the printed statements and frozen with
its evidence. The SEC recipes stay as a drift report only.

## Building one filing's slice

For each field:
1. Read the value from the printed statements (and their notes) for the filing's own fiscal year, in millions of
   dollars, or millions of shares for share counts.
2. Compare it with the value the SEC tags give through the recipes (`sec_xbrl.py`, the fields' `tags` / `recipe`).
3. They agree (within 0.5%, the rounding in a "$ millions" table): status `agreed`, source `tag`.
4. They disagree, or no tag holds the value: decide from the printed evidence by the rules below. Status `decided`,
   source `printed` (one printed line), or `derived` (a sum or difference of printed lines, each named in `basis`), and
   a `reason` saying why the tag value is not the field.
5. The filing does not settle it (two readings both fit the rule): status `unclear`, value empty, with the reason. An
   unclear cell is left out of the score; never guess.
6. The filing does not report the line at all (no inventory): status `not_in_filing`. A missing operating income line
   is derived (see operating_income below).

`basis` names what the value adds up: tags (`DebtCurrent + LongTermDebtNoncurrent`) or printed rows
(`Short-term debt 977 + Long-term debt 39,781`).

## General rules

- **Consolidated figures, as reported for the year in its own 10-K.** A later restatement is not used.
- **Signs:** income-statement and cash-flow totals are signed as reported (a loss is negative). Capital expenditures,
  D&A, stock-based compensation and interest expense are positive amounts. Tax expense is positive, a benefit negative.
- **Captive finance arms are consolidated** (Caterpillar Financial, John Deere Financial). Debt includes the financial
  services borrowings and capital expenditures include equipment leased to others: the valuation uses consolidated
  revenue and cash flow, so leaving the finance arm out of debt and capex alone would mix two companies.
- **Leases are not debt.** Finance and operating lease liabilities are left out of total debt, and finance-lease interest
  is left out of interest expense. When a printed debt line includes finance leases, the finance-lease amount the
  filing prints or tags is removed; when the filing gives no such amount, the printed line is used and the reason
  says so.
- **A combined line gives way to the narrower amount** when the filing prints it: "accounts payable and accrued
  liabilities" becomes the accounts-payable line of the note; "accounts and notes receivable" the trade receivables.
  With no split anywhere, the combined line is used and the reason says so (also for cash printed together with
  restricted cash).
- **A figure tagged only outside the statements** (in MD&A text, say) does not make a statement line: a field the
  statements do not print is `not_in_filing`.

## Field rules

### Free cash flow

- **revenue:** total revenue as S-X 5-03 caption 1 defines it, the top revenue line before any cost: membership fees,
  alliance revenue and royalties are in. Income from equity affiliates, interest and other income printed in the same
  "revenues and other income" block are out.
- **operating_income:** GAAP operating income as printed, after restructuring and impairments. A filer that prints no
  operating income line gets a `decided` cell with source `derived`: pre-tax income less every non-operating item the
  statement prints as its own line inside it (interest expense, except for a filer with a finance arm whose interest is
  the cost of its finance revenue; interest and investment income; other non-operating income or expense; equity-method
  income; non-service pension cost; gains or losses on extinguishing debt). Restructuring, impairments, amortization,
  in-process R&D and litigation stay operating. `basis` lists the removed lines.
- **pretax_income:** the line printed directly above the income-tax line, the base the tax is charged on. When equity
  income is shown after tax (AMD), pretax income excludes it.
- **income_tax_expense:** the income-statement provision, current plus deferred.
- **depreciation_amortization:** the operating cash-flow add-back for depreciation and amortization of PP&E and
  intangibles, summed when printed as two lines. Amortization of contract costs, debt costs or operating-lease
  right-of-use assets on their own lines are not D&A. When the add-back line also names "other" and no note splits it,
  the line is used and the reason says so.
- **capital_expenditures:** gross cash paid for property, plant and equipment in investing cash flow (with intangibles
  when printed in the same line, and equipment leased to others), before asset-sale proceeds.
- **operating_cash_flow:** net cash from operating activities as printed. When the filer prints a continuing-operations
  subtotal and a discontinued-operations line, the continuing subtotal: the part that recurs, which the forecast
  projects.
- **stock_based_compensation:** the operating cash-flow add-back. When no add-back line is printed, the
  stock-compensation expense from the notes; an equity-statement line is used only when it is labelled as the expense
  ("amortization of stock-based awards"), since a plain equity credit can include settlements. The notes' expense may
  be stated in sentences (one figure per award type, added up) and may be a net benefit; a figure the notes give only
  after tax is not the expense, and with no pre-tax figure the cell is `unclear`.

### Valuation bridge

- **total_debt:** commercial paper, short-term borrowings, the current part of long-term debt and long-term debt at
  the year-end, as on the balance sheet (no double count when a note repeats a line).
- **cash_and_equivalents:** cash and cash equivalents on the balance sheet; restricted cash is out.
- **marketable_securities:** current plus non-current marketable securities (debt securities and listed shares at fair
  value, wherever the notes place them, other non-current assets included), with short-term investments (time
  deposits and similar maturing within a year). Long-term investments count only when the notes show they are
  marketable; a long-term investment line the notes do not break down makes the cell `unclear`, and so do securities
  the statements show are held (purchases, unrealized gains) inside a line no note breaks down. Equity-method and
  private stakes are out; so are fair-value levels that mix them in with no split.
- **noncontrolling_interests:** noncontrolling interests in equity plus redeemable (mezzanine) ones, each counted once;
  0 for a filer with none.
- **weighted_diluted_shares:** the weighted-average diluted share count used for diluted EPS.
- **period_end_shares_outstanding:** common shares outstanding at the year-end, all classes summed (from the balance
  sheet, the equity statement or the share note; not the cover-page count of a later date).

### Working capital and returns

- **net_income:** net income attributable to the parent's shareholders.
- **net_income_total:** consolidated net income including noncontrolling interests (the cash-flow statement's start).
- **accounts_receivable:** trade receivables, net of allowance.
- **inventories:** inventories, net; `not_in_filing` for a filer with none.
- **accounts_payable:** trade payables (see the combined-line rule), plus supplier finance (supply chain finance)
  obligations the note prints as a part of the payables line: they are unpaid supplier bills. Partners' shares of
  revenue, sundry and accrued balances the note prints apart are left out.
- **current_assets, current_liabilities, total_assets:** the balance-sheet totals.
- **stockholders_equity:** the parent's equity, signed as reported (negative after large buybacks).
- **interest_expense:** gross interest expense on debt, from the income statement or its note; interest income is not
  netted, capitalized interest is left out. Finance-lease interest is removed from the printed line when the filing
  prints its amount, also when the filing does not say which line holds it: it is normally presented with other
  interest expense. It is not removed when the filing prints it on a line of its own. When the filing shows that only
  part of it is in the line, without the split, the cell is `unclear`.
