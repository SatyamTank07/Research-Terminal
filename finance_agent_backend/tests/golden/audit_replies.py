"""Canned Financial Auditor replies for golden runs, keyed by (ticker, fiscal year).

AUDIT_REPLIES answer the judge call. TSLA sells automotive regulatory credits to other carmakers: revenue at almost
no cost, reported inside operating income, and shrinking as the credit regimes wind down. The canned judge strips
each year's credit sales from operating income, citing the real FY2025 income statement chunk that prints them, so
the cited-figure screen, the re-run and the normalized margin the Forecaster reads all run end to end.

AUDIT_WRITE_REPLIES answer the write call. Every figure in them is in the final audit; a sentence with any other
figure would be dropped by the figure check and the snapshot would show it.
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
    "**Earnings Quality** Operating income rose 7.98% to $133,050M and net income reached $112,010M; no one-off "
    "items were normalized, accruals were $528M and the effective tax rate was 15.61%. Non-operating income was "
    "-0.24% of operating income, so reported earnings are core earnings.\n\n"
    "**Cash Flow Durability** Operating cash flow of $111,482M ran slightly below net income of $112,010M. Free cash "
    "flow fell 9.23% to $98,767M as operating cash flow dropped $6,772M and capex rose $3,268M; SBC-adjusted free "
    "cash flow was $85,904M.\n\n"
    "**Margins & Cost Structure** Gross margin widened 70 bps to 46.91% and operating margin 46 bps to 31.97%, "
    "although operating expenses grew 8.15% against revenue growth of 6.43%. The cash conversion cycle was "
    "-71.1 days.\n\n"
    "**Balance Sheet & Returns** Liquid cash of $132,420M exceeds total debt of $98,657M, a net cash position of "
    "$33,763M, with a current ratio of 0.89x. ROIC is 478.82% on average capital and ROE 171.42%, both inflated by a "
    "small equity base; diluted shares fell 2.62%.\n\n"
    "**Forensic Findings & Monitoring** EARNINGS_QUALITY_DIVERGENCE (high): net income rose 19.50% while operating "
    "cash flow fell 5.73%. Monitor whether operating cash flow catches up with earnings next year."
)

TSLA_SUMMARY = (
    "**Earnings Quality** Reported operating income of $4,355M includes $1,993M of automotive regulatory credit "
    "sales; removing them leaves normalized operating income of $2,362M (2.49% margin) and normalized net income of "
    "$2,338M. Credits were 45.8% of FY2025 operating income, up from 20.1% in FY2023, and non-operating income added "
    "another 21.19%.\n\n"
    "**Cash Flow Durability** Operating cash flow of $14,747M is well above net income of $3,794M. Free cash flow "
    "rose $2,639M to $6,220M, but a $2,815M capex cut explains 106.7% of that increase, so it reflects lower "
    "reinvestment rather than stronger cash generation; SBC-adjusted free cash flow was $3,395M.\n\n"
    "**Margins & Cost Structure** Operating margin fell 265 bps to 4.59% as operating expenses grew 22.80% against "
    "revenue growth of -2.93%; gross margin was 18.03%.\n\n"
    "**Balance Sheet & Returns** Liquid cash of $44,059M against total debt of $8,376M gives a net cash position of "
    "$35,683M and a current ratio of 2.16x. ROIC is 6.99% on average capital and ROE 4.89%; period-end shares rose "
    "16.64% to 3,751M.\n\n"
    "**Forensic Findings & Monitoring** NON_CORE_INCOME_DEPENDENCE (high) and SHARE_DILUTION (high) lead the "
    "findings, with SBC_INTENSITY, CAPEX_DRIVEN_FCF and MARGIN_COMPRESSION (medium) behind them. Monitor credit "
    "revenue as the credit regimes wind down, and whether capex recovers."
)

AUDIT_WRITE_REPLIES = {
    ("AAPL", 2025): {"auditor_summary": AAPL_SUMMARY},
    ("TSLA", 2025): {"auditor_summary": TSLA_SUMMARY},
}
