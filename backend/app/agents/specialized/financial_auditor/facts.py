"""The facts the auditor summary (and later writers) may cite, built from the final audit's own fields.

Every id is `<line>_FY<year>` (`period_id`), so a sentence can only name a figure on the row and year it belongs to.
A field the audit left empty (unknown debt, no operating line) is never offered, so prose cannot cite it. Changes
against the prior year are computed here: bps for margins and rates, % for money lines. Each line's source is its
audit field and year; a computed change has none.

Takes the audit as a dict (the write step's audit, or `FinancialAuditOutput.model_dump()`), so the Auditor and the
Synthesizer build the same ids.
"""

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from app.agents.shared.facts import FactList, Unit, period_id
from app.agents.specialized.financial_auditor.modules.earnings_normalization import PLACE_WORDS

Line = Tuple[str, str, str, Unit]  # (audit field, fact line, label, unit)

HISTORY_LINES: Tuple[Line, ...] = (
    ("revenue", "revenue", "Revenue", "usd_m"),
    ("gross_profit", "gross_profit", "Gross profit", "usd_m"),
    ("operating_income", "operating_income", "Operating income", "usd_m"),
    ("net_income", "net_income", "Net income", "usd_m"),
    ("operating_cash_flow", "operating_cash_flow", "Operating cash flow", "usd_m"),
    ("capital_expenditures", "capex", "Capital expenditures", "usd_m"),
    ("free_cash_flow", "free_cash_flow", "Free cash flow", "usd_m"),
    ("depreciation_amortization", "depreciation_amortization", "Depreciation and amortization", "usd_m"),
    ("interest_expense", "interest_expense", "Interest expense", "usd_m"),
    ("gross_margin_pct", "gross_margin", "Gross margin", "pct"),
    ("operating_margin_pct", "operating_margin", "Operating margin", "pct"),
    ("net_margin_pct", "net_margin", "Net margin", "pct"),
    ("fcf_conversion_pct", "fcf_conversion", "FCF conversion (FCF / net income)", "pct"),
)
COST_LINES: Tuple[Line, ...] = (
    ("operating_expenses", "operating_expenses", "Operating expenses", "usd_m"),
)
QUALITY_LINES: Tuple[Line, ...] = (
    ("accruals", "accruals", "Accruals (net income minus operating cash flow)", "usd_m"),
    ("sloan_accruals_ratio_pct", "sloan_accruals_ratio", "Sloan accruals ratio", "pct"),
    ("stock_based_compensation", "sbc", "Stock-based compensation", "usd_m"),
    ("sbc_to_ocf_pct", "sbc_to_ocf", "SBC as a share of operating cash flow", "pct"),
    ("sbc_to_operating_income_pct", "sbc_to_operating_income", "SBC as a share of operating income", "pct"),
    ("sbc_adjusted_fcf", "sbc_adjusted_fcf", "SBC-adjusted free cash flow", "usd_m"),
    ("non_operating_income", "non_operating_income", "Non-operating income (pre-tax minus operating)", "usd_m"),
    ("non_operating_to_operating_income_pct", "non_operating_share",
     "Non-operating income as a share of operating income", "pct"),
    ("effective_tax_rate_pct", "effective_tax_rate", "Effective tax rate", "pct"),
    ("deferred_tax_to_net_income_pct", "deferred_tax_share", "Deferred tax as a share of net income", "pct"),
    ("adjustments_pct_of_operating_income", "adjustments_share",
     "One-off adjustments as a share of operating income", "pct"),
    ("normalized_operating_income", "normalized_operating_income", "Normalized operating income", "usd_m"),
    ("normalized_operating_margin_pct", "normalized_operating_margin", "Normalized operating margin", "pct"),
    ("normalized_net_income", "normalized_net_income", "Normalized net income", "usd_m"),
    ("normalized_net_margin_pct", "normalized_net_margin", "Normalized net margin", "pct"),
)
WORKING_CAPITAL_LINES: Tuple[Line, ...] = (
    ("dso_days", "dso", "Days sales outstanding (days)", "days"),
    ("dio_days", "dio", "Days inventory outstanding (days)", "days"),
    ("dpo_days", "dpo", "Days payables outstanding (days)", "days"),
    ("cash_conversion_cycle_days", "cash_conversion_cycle", "Cash conversion cycle (days)", "days"),
)
INTENSITY_LINES: Tuple[Line, ...] = (
    ("capex_to_revenue_pct", "capex_to_revenue", "Capex as a share of revenue", "pct"),
    ("capex_to_depreciation", "capex_to_depreciation", "Capex to depreciation", "x"),
    ("ocf_change", "ocf_dollar_change", "Operating cash flow change in dollars vs prior year", "usd_m"),
    ("capex_change", "capex_dollar_change", "Capex change in dollars vs prior year", "usd_m"),
    ("fcf_change", "fcf_dollar_change", "Free cash flow change in dollars vs prior year", "usd_m"),
    ("fcf_change_from_capex_pct", "fcf_change_from_capex", "Share of the FCF change explained by capex", "pct"),
)
SHARE_LINES: Tuple[Line, ...] = (
    ("diluted_weighted_shares", "diluted_shares", "Weighted diluted shares", "shares_m"),
    ("diluted_share_growth_pct", "diluted_share_growth", "Diluted share count growth", "pct"),
    ("period_end_shares_outstanding", "period_end_shares", "Period-end shares outstanding", "shares_m"),
    ("period_end_share_growth_pct", "period_end_share_growth", "Period-end share count growth", "pct"),
)
BALANCE_LINES: Tuple[Line, ...] = (
    ("cash_and_equivalents", "cash", "Cash and equivalents", "usd_m"),
    ("marketable_securities", "marketable_securities", "Marketable securities", "usd_m"),
    ("total_liquid_cash", "liquid_cash", "Liquid cash (cash plus all marketable securities)", "usd_m"),
    ("short_term_debt", "short_term_debt", "Short-term debt", "usd_m"),
    ("long_term_debt", "long_term_debt", "Long-term debt", "usd_m"),
    ("total_debt", "total_debt", "Total debt", "usd_m"),
    ("stockholders_equity", "stockholders_equity", "Stockholders' equity", "usd_m"),
    ("noncontrolling_interests", "noncontrolling_interests", "Noncontrolling interests", "usd_m"),
    ("current_assets", "current_assets", "Current assets", "usd_m"),
    ("current_liabilities", "current_liabilities", "Current liabilities", "usd_m"),
    ("total_assets", "total_assets", "Total assets", "usd_m"),
)
RETURN_LINES: Tuple[Line, ...] = (
    ("tax_rate_used_pct", "tax_rate_used", "Tax rate used for NOPAT", "pct"),  # filled from effective_tax_rate_pct
    ("nopat", "nopat", "NOPAT", "usd_m"),
    ("invested_capital", "invested_capital", "Invested capital", "usd_m"),
    ("roic_pct", "roic", "ROIC", "pct"),
    ("roic_on_gross_capital_pct", "roic_gross_capital", "ROIC on gross capital (cash not netted)", "pct"),
    ("roe_pct", "roe", "ROE", "pct"),
)
SOLVENCY_LINES: Tuple[Line, ...] = (
    ("ebitda", "ebitda", "EBITDA", "usd_m"),
    ("net_debt_to_ebitda", "net_debt_to_ebitda", "Net debt to EBITDA", "x"),
    ("current_ratio", "current_ratio", "Current ratio", "x"),
    ("total_debt_to_equity", "debt_to_equity", "Total debt to equity", "x"),
)
# Lines whose prior-year change is offered: % for money lines, bps for margins and rates.
CHANGE_LINES: Tuple[Tuple[str, str], ...] = (
    ("revenue", "Revenue"),
    ("gross_profit", "Gross profit"),
    ("operating_income", "Operating income"),
    ("net_income", "Net income"),
    ("operating_cash_flow", "Operating cash flow"),
    ("capex", "Capital expenditures"),
    ("free_cash_flow", "Free cash flow"),
    ("operating_expenses", "Operating expenses"),
    ("sbc", "Stock-based compensation"),
    ("gross_margin", "Gross margin"),
    ("operating_margin", "Operating margin"),
    ("net_margin", "Net margin"),
    ("normalized_operating_margin", "Normalized operating margin"),
    ("effective_tax_rate", "Effective tax rate"),
)


def audit_facts(audit: Mapping[str, Any]) -> FactList:
    """Every figure of the final audit a summary may cite, by line and fiscal year."""
    facts = FactList()
    for key, lines in (
        ("multi_year_history", HISTORY_LINES),
        ("cost_structure", COST_LINES),
        ("earnings_quality", QUALITY_LINES),
        ("working_capital", WORKING_CAPITAL_LINES),
        ("capital_intensity", INTENSITY_LINES),
        ("share_count_history", SHARE_LINES),
    ):
        for row in audit.get(key) or []:
            _add_lines(facts, row, row["fiscal_year"], lines)
    for row in audit.get("earnings_quality") or []:
        _add_adjustments(facts, row["fiscal_year"], row.get("adjustments") or [])

    years = sorted({row["fiscal_year"] for row in audit.get("multi_year_history") or []})
    for prior, year in zip(years, years[1:]):
        for line, label in CHANGE_LINES:
            facts.add_change(line, label, year, prior)

    balance = audit.get("balance_sheet") or {}
    year = balance.get("fiscal_year") or (years[-1] if years else None)
    if year is not None:
        _add_lines(facts, balance, year, BALANCE_LINES)
        _add_net_debt(facts, balance.get("net_debt"), year)
        returns = dict(audit.get("profitability_and_return_ratios") or {})
        returns["tax_rate_used_pct"] = returns.get("effective_tax_rate_pct")
        _add_lines(facts, returns, year, RETURN_LINES)
        _add_lines(facts, audit.get("solvency_and_liquidity_ratios") or {}, year, SOLVENCY_LINES)
    return facts


def field_source(field: str, year: int) -> Tuple[str, str, int]:
    """The source key of an audit field's value for one year (the report citer maps it to its statement rows)."""
    return ("field", field, year)


def _add_lines(facts: FactList, row: Mapping[str, Any], year: int, lines: Iterable[Line]) -> None:
    for field, line, label, unit in lines:
        facts.add_period(line, label, year, row.get(field), unit, source=field_source(field, year))


def _add_net_debt(facts: FactList, net_debt: Optional[float], year: int) -> None:
    """Net debt as a positive net-debt or net-cash fact, so the slot's name says which side it is on."""
    if net_debt is None:
        return
    source = field_source("net_debt", year)
    if net_debt > 0:
        facts.add_period("net_debt", "Net debt (total debt minus liquid cash)", year, net_debt, "usd_m", source)
    else:
        facts.add_period("net_cash", "Net cash (liquid cash minus total debt)", year, -net_debt, "usd_m", source)


def _add_adjustments(facts: FactList, year: int, adjustments: List[Mapping[str, Any]]) -> None:
    """Each applied one-off, numbered in audit order: its label, direction and the line it affects are the label."""
    for n, adjustment in enumerate(adjustments, start=1):
        direction = "inflated" if adjustment.get("direction") == "inflated_reported_earnings" else "depressed"
        affects = PLACE_WORDS[adjustment.get("affects") or "operating_income"]
        label = f"One-off: {adjustment.get('label')} ({direction} reported {affects})"
        chunk = adjustment.get("source_chunk_id")
        source = ("chunks", (chunk,), "Statement table the auditor cited for the one-off") if chunk else None
        facts.add(period_id(f"one_off_{n}", year), f"{label}, FY{year}", adjustment.get("amount"), "usd_m", year,
                  source)


def describe_audit(audit: Mapping[str, Any]) -> Dict[str, Any]:
    """The audit's words a summary needs beside its figures: bases, sources, debt status and findings."""
    balance = audit.get("balance_sheet") or {}
    returns = audit.get("profitability_and_return_ratios") or {}
    solvency = audit.get("solvency_and_liquidity_ratios") or {}
    unread_debt = [name.replace("_", "-") for name in balance.get("unreadable_debt") or []]
    split_only = bool(unread_debt) and balance.get("total_debt") is not None
    return {
        "capital_basis": returns.get("capital_basis"),
        "tax_rate_source": returns.get("tax_rate_source"),
        "equity_status": returns.get("equity_status"),
        "share_count_source": balance.get("share_count_source"),
        "net_cash_position": balance.get("net_cash_position"),
        "unreadable_debt": [] if split_only else unread_debt,
        **({"securities_left_out_of_liquid_cash": [part["label"] for part in balance["uncounted_securities"]]}
           if balance.get("uncounted_securities") else {}),
        **({"noncontrolling_interests": "not read"} if balance.get("unread_noncontrolling_interests") else {}),
        **({"debt_split": "unknown; total debt is known"} if split_only else {}),
        **({"liquid_cash": "unknown"} if balance and balance.get("total_liquid_cash") is None else {}),
        "net_debt_to_ebitda_reading": solvency.get("net_debt_to_ebitda_interpretation"),
        "findings": [
            {"code": f.get("code"), "severity": f.get("severity"), "fiscal_year": f.get("fiscal_year"),
             "metric": f.get("metric")}
            for f in audit.get("forensic_findings") or []
        ],
    }


__all__ = ["audit_facts", "describe_audit", "field_source"]
