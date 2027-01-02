"""Canned Financial Auditor replies for golden runs, keyed by (ticker, fiscal year).

AUDIT_REPLIES answer the judge call. TSLA sells automotive regulatory credits to other carmakers: revenue at almost
no cost, reported inside operating income, and shrinking as the credit regimes wind down. The canned judge strips
each year's credit sales from operating income, citing the real FY2025 income statement chunk that prints them, so
the cited-figure screen, the re-run and the normalized margin the Forecaster reads all run end to end.

AUDIT_WRITE_REPLIES answer the write call, in fact-slot form as the model writes it. Every slot names a fact of the
final audit; a sentence with an unknown slot or a typed figure would be dropped and the snapshot would show it.
"""

TSLA_FY2025_INCOME_STATEMENT = "02244951-6838-48f7-b148-a35a7a8e2853"


def _credits(year: int, amount: float) -> dict:
    return {
        "fiscal_year": year,
        "label": "Automotive regulatory credits",
        "amount": amount,
        "direction": "inflated_reported_earnings",
        "affects": "operating_income",
        "rationale": "Credit sales to other manufacturers are non-core, near-100%-margin revenue that shrinks as "
                     "emission-credit regimes wind down.",
        "source_chunk_id": TSLA_FY2025_INCOME_STATEMENT,
    }


AUDIT_REPLIES = {
    ("TSLA", 2025): {
        "corrections": [],
        "normalization_adjustments": [_credits(2023, 1790.0), _credits(2024, 2763.0), _credits(2025, 1993.0)],
        "restatement_notes": [],
        "citations": [{"chunk_id": TSLA_FY2025_INCOME_STATEMENT}],
    },
}

AAPL_SUMMARY = (
    "**Earnings Quality** Operating income rose {operating_income_change_FY2025} to {operating_income_FY2025} and net "
    "income reached {net_income_FY2025}; no one-off items were normalized, accruals were {accruals_FY2025} and the "
    "effective tax rate was {effective_tax_rate_FY2025}. Non-operating income was {non_operating_share_FY2025} of "
    "operating income, so reported earnings are core earnings.\n\n"
    "**Cash Flow Durability** Operating cash flow of {operating_cash_flow_FY2025} ran slightly below net income of "
    "{net_income_FY2025}. Free cash flow moved {free_cash_flow_change_FY2025} to {free_cash_flow_FY2025} as operating "
    "cash flow moved by {ocf_dollar_change_FY2025} and capex by {capex_dollar_change_FY2025}; SBC-adjusted free cash "
    "flow was {sbc_adjusted_fcf_FY2025}.\n\n"
    "**Margins & Cost Structure** Gross margin moved {gross_margin_change_FY2025} to {gross_margin_FY2025} and "
    "operating margin {operating_margin_change_FY2025} to {operating_margin_FY2025}, although operating expenses grew "
    "{operating_expenses_change_FY2025} against revenue growth of {revenue_change_FY2025}. The cash conversion cycle "
    "was {cash_conversion_cycle_FY2025} days.\n\n"
    "**Balance Sheet & Returns** Liquid cash of {liquid_cash_FY2025} exceeds total debt of {total_debt_FY2025}, a net "
    "cash position of {net_cash_FY2025}, with a current ratio of {current_ratio_FY2025}. ROIC is {roic_FY2025} on "
    "average capital and ROE {roe_FY2025}, both inflated by a small equity base; diluted share count growth was "
    "{diluted_share_growth_FY2025}.\n\n"
    "**Forensic Findings & Monitoring** No high or medium finding was raised: net income moved "
    "{net_income_change_FY2025} while operating cash flow moved {operating_cash_flow_change_FY2025}. Monitor whether "
    "operating cash flow catches up with earnings next year."
)

TSLA_SUMMARY = (
    "**Earnings Quality** Reported operating income of {operating_income_FY2025} includes {one_off_1_FY2025} of "
    "automotive regulatory credit sales; removing them leaves normalized operating income of "
    "{normalized_operating_income_FY2025} ({normalized_operating_margin_FY2025} margin) and normalized net income of "
    "{normalized_net_income_FY2025}. Credits were {adjustments_share_FY2025} of FY2025 operating income, up from "
    "{adjustments_share_FY2023} in FY2023, and non-operating income added another {non_operating_share_FY2025}.\n\n"
    "**Cash Flow Durability** Operating cash flow of {operating_cash_flow_FY2025} is well above net income of "
    "{net_income_FY2025}. Free cash flow rose {fcf_dollar_change_FY2025} to {free_cash_flow_FY2025}, but a capex change "
    "of {capex_dollar_change_FY2025} explains {fcf_change_from_capex_FY2025} of that increase, so it reflects lower "
    "reinvestment rather than stronger cash generation; SBC-adjusted free cash flow was {sbc_adjusted_fcf_FY2025}."
    "\n\n"
    "**Margins & Cost Structure** Operating margin moved {operating_margin_change_FY2025} to "
    "{operating_margin_FY2025} as operating expenses grew {operating_expenses_change_FY2025} against revenue growth "
    "of {revenue_change_FY2025}; gross margin was {gross_margin_FY2025}.\n\n"
    "**Balance Sheet & Returns** Liquid cash of {liquid_cash_FY2025} against total debt of {total_debt_FY2025} gives "
    "a net cash position of {net_cash_FY2025} and a current ratio of {current_ratio_FY2025}. ROIC is {roic_FY2025} "
    "on average capital and ROE {roe_FY2025}; period-end shares rose {period_end_share_growth_FY2025} to "
    "{period_end_shares_FY2025}.\n\n"
    "**Forensic Findings & Monitoring** NON_CORE_INCOME_DEPENDENCE (high) and SHARE_DILUTION (high) lead the "
    "findings, with SBC_INTENSITY, CAPEX_DRIVEN_FCF and MARGIN_COMPRESSION (medium) behind them. Monitor credit "
    "revenue as the credit regimes wind down, and whether capex recovers."
)

AUDIT_WRITE_REPLIES = {
    ("AAPL", 2025): {"auditor_summary": AAPL_SUMMARY},
    ("TSLA", 2025): {"auditor_summary": TSLA_SUMMARY},
}
