"""What each field means, in plain accounting words: the definitions a confidence or decision model reads.

Written from the answer key's field rules (`evals/extraction/answer_key/README.md`), so a model judges a pick against
the same definition the key grades it by. Amounts are consolidated, for the fiscal year (or at its year-end), as the
filing reports them.
"""

from typing import Dict

FIELD_DEFINITIONS: Dict[str, str] = {
    "revenue": "Total revenue: the top revenue line before any cost. Membership fees, royalties and similar revenue are "
               "in; income from equity affiliates, interest and other income printed in the same block are out.",
    "cost_of_revenue": "Cost of revenue (cost of sales, cost of goods sold) as printed on the income statement.",
    "gross_profit": "Gross profit: revenue less cost of revenue, as printed.",
    "operating_expenses": "Total operating expenses as printed on the income statement.",
    "operating_income": "Operating income (loss) as printed, after restructuring and impairments. When the "
                        "statement prints none: pre-tax income less the non-operating lines inside it (interest, investment and other "
                        "non-operating income, equity-method income, non-service pension cost).",
    "interest_income": "Interest income as printed on the income statement.",
    "interest_expense": "Gross interest expense on debt. Interest income is not netted; finance-lease interest and "
                        "capitalized interest are left out.",
    "pretax_income": "Income before income taxes: the line printed directly above the income-tax line, the base the "
                     "tax is charged on. Equity income shown after tax is not in it.",
    "income_tax_expense": "The income-statement provision for income taxes, current plus deferred; a benefit is "
                          "negative.",
    "net_income_total": "Consolidated net income including noncontrolling interests (where the cash flow statement "
                        "starts).",
    "net_income": "Net income attributable to the parent company's shareholders.",
    "weighted_diluted_shares": "The weighted-average diluted share count used for diluted earnings per share.",
    "operating_cash_flow": "Net cash from operating activities. When continuing and discontinued operations are printed "
                           "apart, the continuing-operations subtotal.",
    "capital_expenditures": "Gross cash paid for property, plant and equipment in investing activities (with "
                            "intangibles when printed in the same line, and equipment leased to others), before "
                            "proceeds from asset sales.",
    "depreciation_amortization": "The operating cash flow add-back for depreciation and amortization of property and "
                                 "intangibles, summed when printed as two lines. Amortization of contract costs, debt "
                                 "costs or lease right-of-use assets on their own lines is not included.",
    "stock_based_compensation": "The operating cash flow add-back for stock-based compensation (the pre-tax expense).",
    "deferred_income_taxes": "The operating cash flow adjustment for deferred income taxes.",
    "cash_and_equivalents": "Cash and cash equivalents on the balance sheet; restricted cash is out. When the filing "
                            "prints cash only together with restricted cash, with no split anywhere, that line is used.",
    "marketable_securities": "Marketable securities, current plus non-current (debt securities and listed shares at "
                             "fair value), with short-term investments. Equity-method and private stakes are out.",
    "accounts_receivable": "Trade accounts receivable, net of allowance. A combined line gives way to the trade amount "
                           "when the filing prints it; with no split anywhere, the combined line is used.",
    "inventories": "Inventories, net.",
    "accounts_payable": "Trade accounts payable. A combined line with accrued liabilities gives way to the payables "
                        "amount when the filing prints it; with no split anywhere, the combined line is used.",
    "current_assets": "Total current assets on the balance sheet.",
    "current_liabilities": "Total current liabilities on the balance sheet.",
    "total_assets": "Total assets on the balance sheet.",
    "stockholders_equity": "The parent company's stockholders' equity, before noncontrolling interests, signed as "
                           "reported.",
    "noncontrolling_interests": "Noncontrolling interests in equity plus redeemable (mezzanine) noncontrolling "
                                "interests, each counted once.",
    "short_term_debt": "Commercial paper, short-term borrowings and the current portion of long-term debt at the "
                       "year-end. Lease liabilities are not debt.",
    "long_term_debt": "Long-term debt, non-current portion, at the year-end. Lease liabilities are not debt.",
    "period_end_shares_outstanding": "Common shares outstanding at the year-end, all classes summed (not the cover-page "
                                     "count of a later date).",
}

# What the decision step reads. The confidence step keeps the definitions above: its cut-off was calibrated on them.
# Each wording states the answer key's rule for a case the short definition leaves open.
REVIEW_DEFINITIONS: Dict[str, str] = {
    **FIELD_DEFINITIONS,
    "interest_expense": "Interest expense on debt, as charged in the income statement or its note. Interest income is not "
                        "subtracted from it. Capitalized interest is not part of that charge, so a line printed net of "
                        "capitalized interest is right as it stands. Finance-lease interest is not interest on debt: when "
                        "the filing prints its amount, it is taken off the printed line, also when the filing does not say "
                        "which line holds it, unless it has a line of its own beside interest expense.",
    "depreciation_amortization": "The operating cash flow add-back for depreciation and amortization of property and "
                                 "intangibles, summed when printed as two lines. When that statement prints one line that "
                                 "also names something else (accretion, other), the whole line is used. Amortization of "
                                 "contract costs, debt costs or lease right-of-use assets on lines of their own is not "
                                 "included.",
    "marketable_securities": "Marketable securities, current plus non-current (debt securities and listed shares at fair "
                             "value), with short-term investments. When the filing prints only current or only non-current "
                             "ones, that amount alone is the answer. Cash and cash equivalents, equity-method stakes and "
                             "private stakes are out.",
}
