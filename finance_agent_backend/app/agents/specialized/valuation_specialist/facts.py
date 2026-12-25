"""The facts the valuation commentary (and later writers) may cite, built from the code-built valuation.

Valuation figures are stated at the valuation date, so their ids carry no fiscal year (`enterprise_value`,
`fair_value_per_share`); ids the audit or forecast also use a concept for (terminal growth, net debt) take a `dcf_`
prefix so a merged list never holds one id with two meanings. A figure the build left empty is never offered: in
with net debt unknown there is no equity, per-share, scenario or market fact, and with the share count unknown the
equity value is the last one.
The sensitivity grids are not facts: the commentary describes them in words. Each fact carries the source the
report already cites for that figure.
"""

from typing import Any, Optional

from app.agents.shared.facts import FactList
from app.agents.specialized.valuation_specialist.state_valuation_specialist import ValuationBuild


# Source keys the report citer maps: the valuation is derived from all audited statements of the anchor year;
# net debt and the share count from their balance-sheet rows; market inputs from their provider. Other valuation
# figures are computed (WACC, multiples, reverse DCF) and carry no source.
STATEMENTS = ("statements", None)
NET_DEBT = ("field", "net_debt", None)


def _times_100(value: Optional[float]) -> Optional[float]:
    return None if value is None else value * 100


def valuation_facts(v: ValuationBuild) -> FactList:
    """Every figure of the valuation a commentary may cite."""
    facts = FactList()
    w = v.wacc_audit

    facts.add("pv_explicit_fcf", f"PV of explicit unlevered FCF ({len(v.projected_fcfs)} years)", v.pv_explicit_fcfs,
              "usd_m")
    facts.add("pv_terminal_value", "PV of terminal value", v.pv_terminal_value, "usd_m")
    facts.add("terminal_value_share", "Terminal value share of enterprise value", v.terminal_value_pct_of_ev, "pct",
              source=STATEMENTS)
    facts.add("enterprise_value", "Enterprise value (base case)", v.enterprise_value, "usd_m", source=STATEMENTS)
    facts.add("dcf_terminal_growth", "Terminal (perpetual) growth rate", _times_100(v.terminal_growth_rate), "pct")
    facts.add("terminal_ronic", "Return on new invested capital in the terminal value", v.ronic_used_pct, "pct")
    facts.add("terminal_tax_rate", "Marginal tax rate on terminal NOPAT", v.terminal_tax_rate_pct, "pct")
    facts.add("implied_terminal_ev_ebitda", "Implied terminal EV / EBITDA", v.implied_terminal_ev_ebitda, "x")
    facts.add("implied_terminal_ev_nopat", "Implied terminal EV / NOPAT", v.implied_terminal_ev_nopat, "x")
    facts.add("implied_ev_ebitda", "EV / base-year EBITDA", v.implied_ev_ebitda, "x")
    facts.add("roll_forward_years", "Years the value is rolled forward from the balance-sheet date",
              v.roll_forward_years, "number")

    if v.net_debt is not None:
        if v.net_debt > 0:
            facts.add("dcf_net_debt", "Net debt in the equity bridge", v.net_debt, "usd_m", source=NET_DEBT)
        else:
            facts.add("dcf_net_cash", "Net cash in the equity bridge", -v.net_debt, "usd_m", source=NET_DEBT)
        facts.add("noncontrolling_interests", "Noncontrolling interests in the equity bridge",
                  v.noncontrolling_interests, "usd_m")
    facts.add("equity_value", "Equity value", v.equity_value, "usd_m", source=STATEMENTS)
    if v.implied_fair_value_per_share is not None:
        facts.add("dcf_diluted_shares", "Diluted shares used for the per-share value", v.diluted_shares, "shares_m",
                  source=("field", "valuation_shares_outstanding", None))
    facts.add("fair_value_per_share", "Base-case DCF fair value per share", v.implied_fair_value_per_share,
              "usd_per_share", source=STATEMENTS)

    facts.add("wacc", f"Discount rate applied ({w.wacc_source.replace('_', ' ')})", w.wacc_pct, "pct")
    facts.add("capm_wacc", "CAPM WACC", w.capm_wacc_pct, "pct")
    facts.add("cost_of_equity", "Cost of equity (CAPM)", w.cost_of_equity_pct, "pct")
    facts.add("risk_free_rate", f"Risk-free rate ({w.risk_free_rate_source})", w.risk_free_rate_pct, "pct",
              source=("market", "rf"))
    facts.add("equity_risk_premium", f"Equity risk premium ({w.equity_risk_premium_source})",
              w.equity_risk_premium_pct, "pct", source=("market", "erp"))
    facts.add("beta", f"Beta used ({w.beta_source})", w.beta, "number")  # adjusted or overridden: computed here
    facts.add("beta_raw", "Raw beta as supplied", w.beta_raw, "number", source=("market", "beta"))
    facts.add("cost_of_debt_pre_tax", f"Pre-tax cost of debt ({w.cost_of_debt_source.replace('_', ' ')})",
              w.cost_of_debt_pre_tax_pct, "pct")
    facts.add("cost_of_debt_after_tax", "After-tax cost of debt", w.cost_of_debt_after_tax_pct, "pct")
    facts.add("equity_weight", "Equity weight in WACC", w.equity_weight_pct, "pct")
    facts.add("debt_weight", "Debt weight in WACC", w.debt_weight_pct, "pct")

    if v.implied_fair_value_per_share is not None:
        for s in v.scenario_valuations:
            facts.add(f"{s.name}_fair_value", f"{s.name.capitalize()}-case fair value per share",
                      s.fair_value_per_share, "usd_per_share", source=STATEMENTS)
            facts.add(f"{s.name}_probability", f"{s.name.capitalize()}-case probability", _times_100(s.probability),
                      "pct")
            facts.add(f"{s.name}_revenue_cagr", f"{s.name.capitalize()}-case revenue CAGR", s.revenue_cagr_pct, "pct")
        facts.add("probability_weighted_fair_value", "Probability-weighted fair value per share",
                  v.probability_weighted_fair_value, "usd_per_share", source=STATEMENTS)
        facts.add("share_price", "Current share price", v.current_share_price, "usd_per_share",
                  source=("market", "price"))
        facts.add("upside", "Base-case upside (negative = downside) to the share price", v.upside_downside_pct, "pct")

    facts.add("market_implied_growth", "Market-implied revenue CAGR (reverse DCF)", v.market_implied_growth_pct, "pct")
    facts.add("modeled_revenue_cagr", "Modeled revenue CAGR", v.modeled_revenue_cagr_pct, "pct")
    facts.add("market_implied_margin_shift", "Market-implied operating margin shift (reverse DCF)",
              _times_100(v.market_implied_margin_shift_pp), "bps")
    facts.add("modeled_final_margin", "Modeled final-year operating margin", v.modeled_final_margin_pct, "pct")
    facts.add("market_implied_wacc", "Market-implied discount rate (reverse DCF)", v.market_implied_wacc_pct, "pct")
    return facts


def describe_valuation(v: ValuationBuild) -> dict[str, Any]:
    """The valuation's words beside its figures: methods, sources, stance and the reverse-DCF status."""
    w = v.wacc_audit
    return {
        "valuation_date": v.valuation_date,
        "balance_sheet_date": v.balance_sheet_date,
        "discounting_convention": v.discounting_convention,
        "terminal_method": v.terminal_method,
        "wacc_source": w.wacc_source,
        "cost_of_debt_source": w.cost_of_debt_source,
        "capital_structure_source": w.capital_structure_source,
        "stance": v.valuation_stance,
        "reverse_dcf_status": v.reverse_dcf_status,
    }


__all__ = ["describe_valuation", "valuation_facts"]
