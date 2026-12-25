"""Whole-audit tests for the build_audit checklist (every module, real 10-K benchmarks).

Validates:
1. Deterministic calculation of multi-year profitability margins and Free Cash Flow.
2. Effective tax rate derivation with exact provenance tracking and distinct fallback flags.
3. Consistent liquid cash treatment between Net Debt and ROIC Invested Capital.
4. Net cash surplus representation (raw signed negative number + net_cash_position boolean).
5. Sequenced algorithmic forensic red-flag detection (Tier 1 earnings divergence, Tier 2 AR, Tier 3 Inventory).
6. Real-world 10-K benchmarks across Apple (FY25), Tesla (FY25), and Nvidia (FY26).
7. Strict validation guards on diluted share counts scale (preventing silent corruption).
8. Pydantic AliasChoices flexibility for seamless LLM agent calling.
"""

import unittest

from app.agents.specialized.financial_auditor import NormalizationAdjustment
from app.agents.specialized.financial_auditor.agent_financial_auditor import (
    build_audit,
    build_audit_from_inputs,
)
from app.agents.specialized.financial_auditor.context.audit_inputs import AnnualFinancialInput, BalanceSheetInput
from app.agents.specialized.financial_auditor.facts import audit_facts, describe_audit
from app.agents.specialized.financial_auditor.modules.statement_integrity import InputCorrection, apply_input_corrections
from app.agents.specialized.financial_auditor.write import code_summary


class TestBuildAudit(unittest.TestCase):
    """The whole deterministic audit on real filings, and its guards."""

    def test_01_apple_fy2025_audit(self):
        """
        Verify audited calculations and real-world forensic red flag on Apple Inc. FY2025 10-K.
        In FY25, Apple's Net Income grew +19.5% while Operating Cash Flow dropped -5.7%
        due to cash tax payments on prior-year EU accruals.
        """
        annual_financials = [
            AnnualFinancialInput(
                fiscal_year=2023,
                revenue=383285.0,
                gross_profit=169148.0,
                operating_income=114301.0,
                pretax_income=113736.0,
                income_tax_expense=16741.0,
                net_income=96995.0,
                operating_cash_flow=110543.0,
                capital_expenditures=10959.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2024,
                revenue=391035.0,
                gross_profit=180683.0,
                operating_income=123216.0,
                pretax_income=123485.0,
                income_tax_expense=29749.0,
                net_income=93736.0,
                operating_cash_flow=118254.0,
                capital_expenditures=9447.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=416161.0,
                gross_profit=195201.0,
                operating_income=133050.0,
                pretax_income=132729.0,
                income_tax_expense=20719.0,
                net_income=112010.0,
                operating_cash_flow=111482.0,
                capital_expenditures=12715.0,
                depreciation_amortization=11698.0,
            ),
        ]

        balance_sheet = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=35934.0,
            marketable_securities=96486.0,  # 18,763 current + 77,723 non-current
            short_term_debt=20329.0,        # 7,979 commercial paper + 12,350 term debt
            long_term_debt=78328.0,
            stockholders_equity=73733.0,
            weighted_diluted_shares=15004.7,
            current_assets=147957.0,
            current_liabilities=165631.0,
        )

        result = build_audit(annual_financials, balance_sheet)

        # 1. Multi-year history checks
        hist = result["multi_year_history"]
        self.assertEqual(len(hist), 3)

        # FY2025 margins
        fy25 = hist[2]
        self.assertEqual(fy25["fiscal_year"], 2025)
        self.assertAlmostEqual(fy25["gross_margin_pct"], 46.91, places=2)
        self.assertAlmostEqual(fy25["operating_margin_pct"], 31.97, places=2)
        self.assertAlmostEqual(fy25["net_margin_pct"], 26.92, places=2)
        self.assertAlmostEqual(fy25["free_cash_flow"], 98767.0, places=1)  # 111,482 - 12,715
        self.assertAlmostEqual(fy25["revenue_growth_pct"], 6.43, places=2)

        # 2. Tax Rate Derivation (Apple's real effective tax rate ~15.61% vs statutory 21%)
        prof = result["profitability_and_return_ratios"]
        self.assertAlmostEqual(prof["effective_tax_rate_pct"], 15.61, places=1)
        self.assertEqual(prof["tax_rate_source"], "derived_from_10k")

        # 3. Solvency & Liquid Cash Balance Bridge
        bs = result["balance_sheet"]
        self.assertEqual(bs["total_liquid_cash"], 132420.0)  # 35,934 + 96,486
        self.assertEqual(bs["total_debt"], 98657.0)          # 20,329 + 78,328
        self.assertEqual(bs["net_debt"], -33763.0)           # Cash surplus
        self.assertTrue(bs["net_cash_position"])

        solv = result["solvency_and_liquidity_ratios"]
        self.assertEqual(solv["net_debt_to_ebitda_interpretation"], "net_cash_surplus")
        self.assertLess(solv["net_debt_to_ebitda"], 0.0)
        self.assertAlmostEqual(solv["current_ratio"], 0.89, places=2)

        # 4. Forensic Red-Flag Screening (Tier 1 real-world trigger)
        flags = [f["message"] for f in result["forensic_findings"]]
        self.assertTrue(any("EARNINGS QUALITY DIVERGENCE (FY2025)" in f for f in flags))
        self.assertTrue(any("Net income increased by +19.50%" in f for f in flags))

    def test_02_tesla_fy2025_audit(self):
        """Verify Tesla FY2025 audit calculations with net cash position and derived tax rate."""
        annual_financials = [
            AnnualFinancialInput(
                fiscal_year=2023,
                revenue=96773.0,
                gross_profit=17660.0,
                operating_income=8891.0,
                net_income=14974.0,
                operating_cash_flow=13256.0,
                capital_expenditures=8899.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2024,
                revenue=97690.0,
                gross_profit=17450.0,
                operating_income=7076.0,
                net_income=7153.0,
                operating_cash_flow=14923.0,
                capital_expenditures=11342.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=94827.0,
                gross_profit=17094.0,
                operating_income=4355.0,
                pretax_income=4493.0,
                income_tax_expense=638.0,
                net_income=3855.0,
                operating_cash_flow=14747.0,
                capital_expenditures=8527.0,
                depreciation_amortization=6148.0,
            ),
        ]

        balance_sheet = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=16513.0,
            marketable_securities=27546.0,
            short_term_debt=1640.0,
            long_term_debt=6060.0,
            stockholders_equity=78540.0,
            weighted_diluted_shares=3529.0,
            current_assets=68642.0,
            current_liabilities=31714.0,
        )

        result = build_audit(annual_financials, balance_sheet)

        # Tax rate derived ~14.20%
        prof = result["profitability_and_return_ratios"]
        self.assertAlmostEqual(prof["effective_tax_rate_pct"], 14.20, places=1)
        self.assertEqual(prof["tax_rate_source"], "derived_from_10k")

        # FCF positive: 14,747 - 8,527 = 6,220
        fy25 = result["multi_year_history"][2]
        self.assertAlmostEqual(fy25["free_cash_flow"], 6220.0, places=1)

        # Net cash position
        bs = result["balance_sheet"]
        self.assertTrue(bs["net_cash_position"])
        self.assertLess(bs["net_debt"], 0.0)

    def test_03_nvidia_fy2026_audit_and_tier3_inventory_flag(self):
        """
        Verify Nvidia FY2026 audit:
        1. High growth (+65.5% revenue) and exceptional ROIC (>100%).
        2. Tier 3 Inventory red flag: Inventory grew +112.3% while revenue grew +65.5%.
        """
        annual_financials = [
            AnnualFinancialInput(
                fiscal_year=2024,
                revenue=60922.0,
                gross_profit=44301.0,
                operating_income=32972.0,
                net_income=29760.0,
                operating_cash_flow=28090.0,
                capital_expenditures=1068.0,
                accounts_receivable=9999.0,
                inventories=5282.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=130497.0,
                gross_profit=97858.0,
                operating_income=81453.0,
                net_income=72880.0,
                operating_cash_flow=64089.0,
                capital_expenditures=3000.0,
                accounts_receivable=23065.0,
                inventories=10080.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2026,
                revenue=215938.0,
                gross_profit=153463.0,
                operating_income=130387.0,
                pretax_income=141450.0,
                income_tax_expense=21383.0,
                net_income=120067.0,
                operating_cash_flow=102718.0,
                capital_expenditures=4500.0,
                depreciation_amortization=2843.0,
                accounts_receivable=38466.0,
                inventories=21403.0,
            ),
        ]

        balance_sheet = BalanceSheetInput(
            fiscal_year=2026,
            cash_and_equivalents=10605.0,
            marketable_securities=51951.0,
            short_term_debt=999.0,
            long_term_debt=7469.0,
            stockholders_equity=157293.0,
            weighted_diluted_shares=24514.0,
        )

        result = build_audit(annual_financials, balance_sheet)

        # Revenue growth
        fy26 = result["multi_year_history"][2]
        self.assertAlmostEqual(fy26["revenue_growth_pct"], 65.47, places=1)
        self.assertAlmostEqual(fy26["gross_margin_pct"], 71.07, places=1)

        # Derived tax rate ~15.12%
        prof = result["profitability_and_return_ratios"]
        self.assertAlmostEqual(prof["effective_tax_rate_pct"], 15.12, places=1)

        # ROIC > 100%
        self.assertGreater(prof["roic_pct"], 100.0)

        # Net cash surplus of ~$54B
        bs = result["balance_sheet"]
        self.assertEqual(bs["net_debt"], -54088.0)
        self.assertTrue(bs["net_cash_position"])

        # Tier 3 Inventory Red Flag triggered (Inventory grew +112.3% vs Revenue +65.5%)
        flags = [f["message"] for f in result["forensic_findings"]]
        self.assertTrue(any("INVENTORY ACCUMULATION WARNING (FY2026)" in f for f in flags))
        self.assertTrue(any("substantially exceeding revenue growth" in f for f in flags))

    def test_04_tax_rate_provenance_fallbacks(self):
        """Verify the distinct fallback flags for pre-tax losses, tax credits, and missing data."""
        base_bs = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=20.0,
            stockholders_equity=50.0,
            weighted_diluted_shares=10.0,
        )

        # Case A: Pre-tax loss (pretax_income <= 0)
        annual_loss = [
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=100.0,
                gross_profit=20.0,
                operating_income=-15.0,
                pretax_income=-10.0,
                income_tax_expense=2.0,
                net_income=-12.0,
                operating_cash_flow=5.0,
                capital_expenditures=2.0,
            )
        ]
        res_loss = build_audit(annual_loss, base_bs)
        self.assertEqual(res_loss["profitability_and_return_ratios"]["effective_tax_rate_pct"], 21.0)
        self.assertEqual(res_loss["profitability_and_return_ratios"]["tax_rate_source"], "statutory_fallback_due_to_pretax_loss")

        # Case B: Tax benefit (income_tax_expense < 0)
        annual_benefit = [
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=100.0,
                gross_profit=50.0,
                operating_income=25.0,
                pretax_income=20.0,
                income_tax_expense=-5.0,  # tax credit/benefit
                net_income=25.0,
                operating_cash_flow=20.0,
                capital_expenditures=3.0,
            )
        ]
        res_benefit = build_audit(annual_benefit, base_bs)
        self.assertEqual(res_benefit["profitability_and_return_ratios"]["effective_tax_rate_pct"], 21.0)
        self.assertEqual(res_benefit["profitability_and_return_ratios"]["tax_rate_source"], "statutory_fallback_due_to_tax_benefit")

        # Case C: Missing tax data
        annual_missing = [
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=100.0,
                gross_profit=50.0,
                operating_income=25.0,
                net_income=20.0,
                operating_cash_flow=20.0,
                capital_expenditures=3.0,
            )
        ]
        res_missing = build_audit(annual_missing, base_bs)
        self.assertEqual(res_missing["profitability_and_return_ratios"]["effective_tax_rate_pct"], 21.0)
        self.assertEqual(res_missing["profitability_and_return_ratios"]["tax_rate_source"], "statutory_default_not_provided")

    def test_05_share_count_validation_guard(self):
        """Confirm ValueError is raised with clear instructions when shares > 100,000 (thousands/raw units)."""
        with self.assertRaises(ValueError) as ctx:
            BalanceSheetInput(
                fiscal_year=2025,
                cash_and_equivalents=30.0,
                stockholders_equity=50.0,
                weighted_diluted_shares=15004697.0,  # In thousands instead of millions
            )
        self.assertIn("appears to be passed in thousands or raw units", str(ctx.exception))
        self.assertIn("standardized to MILLIONS", str(ctx.exception))

        # Negative share count guard
        with self.assertRaises(ValueError) as ctx_neg:
            BalanceSheetInput(
                fiscal_year=2025,
                cash_and_equivalents=30.0,
                stockholders_equity=50.0,
                weighted_diluted_shares=-5.0,
            )
        self.assertIn("must be strictly positive", str(ctx_neg.exception))

    def test_06_alias_flexibility(self):
        """Confirm Pydantic AliasChoices parse synonyms and the plain-dict audit entry point runs cleanly."""
        raw_annual_dict = [
            {
                "year": 2024,
                "net_sales": 1000.0,
                "gross_margin": 450.0,
                "ebit": 250.0,
                "net_earnings": 180.0,
                "cash_from_operations": 220.0,
                "capex": 50.0,  # Enforced positive magnitude
            },
            {
                "year": 2025,
                "total_net_sales": 1200.0,
                "gross_profit": 550.0,
                "income_from_operations": 320.0,
                "net_income": 240.0,
                "cash_provided_by_operating_activities": 300.0,
                "payments_for_acquisition_of_property_plant_and_equipment": 60.0,
            },
        ]
        raw_bs_dict = {
            "year": 2025,
            "cash": 150.0,
            "short_term_investments": 250.0,
            "commercial_paper": 50.0,
            "term_debt": 200.0,
            "shareholders_equity": 600.0,
            "shares_outstanding": 100.0,
        }

        result = build_audit_from_inputs({
            "annual_financials": raw_annual_dict,
            "balance_sheet": raw_bs_dict,
        })

        self.assertIn("multi_year_history", result)
        self.assertEqual(len(result["multi_year_history"]), 2)
        # Verify CapEx calculation: 300 - 60 = 240
        self.assertEqual(result["multi_year_history"][1]["free_cash_flow"], 240.0)
        # Verify net debt: (50 + 200) - (150 + 250) = 250 - 400 = -150.0
        self.assertEqual(result["balance_sheet"]["net_debt"], -150.0)
        self.assertTrue(result["balance_sheet"]["net_cash_position"])

    def test_07_fcf_conversion_chronically_weak_flag(self):
        """
        Verify Bug Fix 1: Flag chronically weak FCF conversion (< 70%).
        Tests a company with 30% and 27.27% FCF conversion across consecutive years.
        """
        annual_financials = [
            AnnualFinancialInput(
                fiscal_year=2024,
                revenue=500.0,
                gross_profit=250.0,
                operating_income=120.0,
                net_income=100.0,
                operating_cash_flow=105.0,  # OCF > NI, but heavy capex
                capital_expenditures=75.0,  # FCF = 30.0 -> FCF conversion = 30.0%
            ),
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=550.0,
                gross_profit=280.0,
                operating_income=130.0,
                net_income=110.0,
                operating_cash_flow=110.0,
                capital_expenditures=80.0,  # FCF = 30.0 -> FCF conversion = 27.27%
            ),
        ]
        balance_sheet = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=50.0,
            stockholders_equity=200.0,
            weighted_diluted_shares=50.0,
        )

        result = build_audit(annual_financials, balance_sheet)
        flags = [f["message"] for f in result["forensic_findings"]]

        self.assertTrue(
            any("WEAK CASH CONVERSION WARNING" in f for f in flags),
            f"Expected weak cash conversion warning in flags, got: {flags}"
        )
        self.assertTrue(any("chronically weak (< 70%)" in f for f in flags))

    def test_08_negative_stockholders_equity_suppression(self):
        """
        Verify Bug Fix 2: Suppress ROE, ROIC, and Debt/Equity when stockholders' equity < 0.
        Prevents distorted ROIC/ROE and sets explicit equity_status flag and forensic warning.
        """
        annual_financials = [
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=1000.0,
                gross_profit=400.0,
                operating_income=300.0,
                net_income=200.0,
                operating_cash_flow=250.0,
                capital_expenditures=50.0,
            )
        ]
        balance_sheet = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=100.0,
            short_term_debt=50.0,
            long_term_debt=200.0,         # Total debt = 250.0
            stockholders_equity=-100.0,    # Negative equity (-$100M)
            weighted_diluted_shares=50.0,
        )

        result = build_audit(annual_financials, balance_sheet)
        prof = result["profitability_and_return_ratios"]
        solv = result["solvency_and_liquidity_ratios"]
        flags = [f["message"] for f in result["forensic_findings"]]

        # Ratios must be suppressed to None
        self.assertIsNone(prof["roic_pct"])
        self.assertIsNone(prof["roe_pct"])
        self.assertIsNone(solv["total_debt_to_equity"])
        self.assertEqual(prof["equity_status"], "negative_book_equity_ratios_suppressed")

        # Forensic red flag must be emitted
        self.assertTrue(
            any("NEGATIVE BOOK EQUITY WARNING" in f for f in flags),
            f"Expected negative book equity warning in flags, got: {flags}"
        )

    def test_09_non_contiguous_years_and_temporal_mismatch_guards(self):
        """
        Verify Bug Fix 3: Strict validation guards for contiguous years and temporal matching.
        """
        # Case A: Non-contiguous years (FY2023 and FY2025, skipping FY2024)
        non_contiguous_annuals = [
            AnnualFinancialInput(
                fiscal_year=2023,
                revenue=100.0,
                gross_profit=50.0,
                operating_income=20.0,
                net_income=15.0,
                operating_cash_flow=25.0,
                capital_expenditures=5.0,
            ),
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=200.0,
                gross_profit=100.0,
                operating_income=40.0,
                net_income=30.0,
                operating_cash_flow=50.0,
                capital_expenditures=10.0,
            ),
        ]
        valid_bs = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=20.0,
            stockholders_equity=50.0,
            weighted_diluted_shares=10.0,
        )

        with self.assertRaises(ValueError) as ctx_gap:
            build_audit(non_contiguous_annuals, valid_bs)
        self.assertIn("contiguous fiscal years with no gaps", str(ctx_gap.exception))

        # Case B: Temporal mismatch (2023 income statement paired with 2025 balance sheet)
        contiguous_annuals = [
            AnnualFinancialInput(
                fiscal_year=2023,
                revenue=100.0,
                gross_profit=50.0,
                operating_income=20.0,
                net_income=15.0,
                operating_cash_flow=25.0,
                capital_expenditures=5.0,
            )
        ]
        mismatched_bs = BalanceSheetInput(
            fiscal_year=2025,  # Mismatched year
            cash_and_equivalents=20.0,
            stockholders_equity=50.0,
            weighted_diluted_shares=10.0,
        )

        with self.assertRaises(ValueError) as ctx_mismatch:
            build_audit(contiguous_annuals, mismatched_bs)
        self.assertIn("must match the latest annual_financials fiscal year", str(ctx_mismatch.exception))

    def test_10_negative_capex_validation_guard(self):
        """
        Verify Bug Fix 4: Reject negative CapEx values to enforce consistency with positive magnitude policy.
        """
        with self.assertRaises(ValueError) as ctx_capex:
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=100.0,
                gross_profit=50.0,
                operating_income=20.0,
                net_income=15.0,
                operating_cash_flow=25.0,
                capital_expenditures=-12715.0,  # Negative CapEx rejected
            )
        self.assertIn("must be passed as a positive magnitude", str(ctx_capex.exception))

    def test_11_current_liabilities_zero_handling(self):
        """
        Verify Bug Fix 5: Explicit is not None check handles current_liabilities=0.0 cleanly.
        """
        annuals = [
            AnnualFinancialInput(
                fiscal_year=2025,
                revenue=100.0,
                gross_profit=50.0,
                operating_income=20.0,
                net_income=15.0,
                operating_cash_flow=25.0,
                capital_expenditures=5.0,
            )
        ]
        bs_zero_liab = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=20.0,
            stockholders_equity=50.0,
            weighted_diluted_shares=10.0,
            current_assets=50.0,
            current_liabilities=0.0,  # Zero liabilities
        )
        res = build_audit(annuals, bs_zero_liab)
        # Should be None (not divide by zero or raise unhandled exception)
        self.assertIsNone(res["solvency_and_liquidity_ratios"]["current_ratio"])

    def test_12_negative_balance_sheet_fields_guard(self):
        """
        Verify that negative current_liabilities, current_assets, cash, or debt
        raise a ValidationError rather than silently producing garbage or masking extraction errors.
        """
        from pydantic import ValidationError

        # Negative current_liabilities rejected
        with self.assertRaises(ValidationError):
            BalanceSheetInput(
                fiscal_year=2025,
                cash_and_equivalents=20.0,
                stockholders_equity=50.0,
                weighted_diluted_shares=10.0,
                current_liabilities=-50.0,
            )

        # Negative cash_and_equivalents rejected
        with self.assertRaises(ValidationError):
            BalanceSheetInput(
                fiscal_year=2025,
                cash_and_equivalents=-10.0,
                stockholders_equity=50.0,
                weighted_diluted_shares=10.0,
            )

        # Negative short_term_debt rejected
        with self.assertRaises(ValidationError):
            BalanceSheetInput(
                fiscal_year=2025,
                cash_and_equivalents=20.0,
                short_term_debt=-5.0,
                stockholders_equity=50.0,
                weighted_diluted_shares=10.0,
            )

        # But stockholders_equity CAN be legitimately negative
        valid_neg_equity_bs = BalanceSheetInput(
            fiscal_year=2025,
            cash_and_equivalents=20.0,
            stockholders_equity=-50.0,
            weighted_diluted_shares=10.0,
        )
        self.assertEqual(valid_neg_equity_bs.stockholders_equity, -50.0)

    def test_13_null_gross_profit_and_null_debt_handling(self):
        """
        Verify that companies omitting Gross Profit (e.g. single-step, software, banks)
        and balance sheets with null marketable securities / debt do not trigger Pydantic validation errors;
        null securities count as 0, null debt lines are unreadable (total and net debt unknown, not 0).
        """
        tool_input = {
            "annual_financials": [
                {
                    "fiscal_year": 2023,
                    "revenue": 1000.0,
                    "gross_profit": None,
                    "operating_income": 300.0,
                    "net_income": 250.0,
                    "operating_cash_flow": 280.0,
                    "capital_expenditures": 50.0,
                },
                {
                    "fiscal_year": 2024,
                    "revenue": 1200.0,
                    "gross_profit": None,
                    "operating_income": 360.0,
                    "net_income": 300.0,
                    "operating_cash_flow": 330.0,
                    "capital_expenditures": 60.0,
                },
                {
                    "fiscal_year": 2025,
                    "revenue": 1500.0,
                    "gross_profit": None,
                    "operating_income": 450.0,
                    "net_income": 380.0,
                    "operating_cash_flow": 420.0,
                    "capital_expenditures": 70.0,
                },
            ],
            "balance_sheet": {
                "fiscal_year": 2025,
                "cash_and_equivalents": 500.0,
                "marketable_securities": None,
                "short_term_debt": None,
                "long_term_debt": None,
                "stockholders_equity": 1200.0,
                "weighted_diluted_shares": 100.0,
            },
        }

        result = build_audit_from_inputs(tool_input)

        self.assertIn("multi_year_history", result)
        self.assertIn("balance_sheet", result)
        self.assertIn("profitability_and_return_ratios", result)

        # Check that gross_profit and gross_margin_pct are None
        for yr in result["multi_year_history"]:
            self.assertIsNone(yr["gross_profit"])
            self.assertIsNone(yr["gross_margin_pct"])
            self.assertGreater(yr["operating_margin_pct"], 0.0)

        self.assertIsNone(result["profitability_and_return_ratios"]["latest_gross_margin_pct"])
        self.assertEqual(result["profitability_and_return_ratios"]["latest_operating_margin_pct"], 30.0)

        # Null securities count as 0; null debt lines leave total and net debt unknown
        self.assertIsNone(result["balance_sheet"]["short_term_debt"])
        self.assertIsNone(result["balance_sheet"]["long_term_debt"])
        self.assertEqual(result["balance_sheet"]["unreadable_debt"], ["short_term_debt", "long_term_debt"])
        self.assertEqual(result["balance_sheet"]["marketable_securities"], 0.0)
        self.assertEqual(result["balance_sheet"]["total_liquid_cash"], 500.0)
        self.assertIsNone(result["balance_sheet"]["net_debt"])
        self.assertIsNone(result["balance_sheet"]["net_cash_position"])


def _tsla_fy2025_inputs():
    """Complete TSLA FY2023-FY2025 inputs as reported in the FY2025 10-K ($M, shares in M)."""
    return {
        "annual_financials": [
            {"fiscal_year": 2023, "revenue": 96773.0, "gross_profit": 17660.0, "cost_of_revenue": 79113.0,
             "operating_expenses": 8769.0, "operating_income": 8891.0, "pretax_income": 9973.0,
             "income_tax_expense": -5001.0, "net_income": 14997.0, "net_income_total": 14974.0,
             "operating_cash_flow": 13256.0, "capital_expenditures": 8899.0, "depreciation_amortization": 4667.0,
             "stock_based_compensation": 1812.0, "deferred_income_taxes": -6349.0, "diluted_weighted_shares": 3485.0},
            {"fiscal_year": 2024, "revenue": 97690.0, "gross_profit": 17450.0, "cost_of_revenue": 80240.0,
             "operating_expenses": 10374.0, "operating_income": 7076.0, "pretax_income": 8990.0,
             "income_tax_expense": 1837.0, "net_income": 7091.0, "net_income_total": 7153.0,
             "operating_cash_flow": 14923.0, "capital_expenditures": 11342.0, "depreciation_amortization": 5368.0,
             "stock_based_compensation": 1999.0, "deferred_income_taxes": 477.0, "diluted_weighted_shares": 3498.0,
             "accounts_receivable": 4418.0, "inventories": 12017.0, "accounts_payable": 12474.0,
             "total_assets": 122070.0, "period_end_shares_outstanding": 3216.0},
            {"fiscal_year": 2025, "revenue": 94827.0, "gross_profit": 17094.0, "cost_of_revenue": 77733.0,
             "operating_expenses": 12739.0, "operating_income": 4355.0, "pretax_income": 5278.0,
             "income_tax_expense": 1423.0, "net_income": 3794.0, "net_income_total": 3855.0,
             "operating_cash_flow": 14747.0, "capital_expenditures": 8527.0, "depreciation_amortization": 6148.0,
             "stock_based_compensation": 2825.0, "deferred_income_taxes": 123.0, "diluted_weighted_shares": 3528.0,
             "accounts_receivable": 4576.0, "inventories": 12392.0, "accounts_payable": 13371.0,
             "total_assets": 137806.0, "period_end_shares_outstanding": 3751.0},
        ],
        "balance_sheet": {
            "fiscal_year": 2025, "cash_and_equivalents": 16513.0, "marketable_securities": 27546.0,
            "short_term_debt": 1640.0, "long_term_debt": 6736.0, "stockholders_equity": 82137.0,
            "noncontrolling_interests": 728.0, "weighted_diluted_shares": 3528.0,
            "period_end_shares_outstanding": 3751.0, "current_assets": 68642.0, "current_liabilities": 31714.0,
            "total_assets": 137806.0,
        },
        "prior_balance_sheet": {
            "fiscal_year": 2024, "cash_and_equivalents": 16139.0, "marketable_securities": 20424.0,
            "short_term_debt": 2456.0, "long_term_debt": 5757.0, "stockholders_equity": 72913.0,
            "total_assets": 122070.0,
        },
    }


class TestInstitutionalQualityOfEarnings(unittest.TestCase):
    """Quality-of-earnings analytics and forensic findings on complete TSLA FY2025 inputs."""

    @classmethod
    def setUpClass(cls):
        cls.audit = build_audit_from_inputs(_tsla_fy2025_inputs())
        cls.codes = {(f["code"], f["fiscal_year"]) for f in cls.audit["forensic_findings"]}

    def test_01_expected_findings_fire(self):
        for expected in [
            ("NON_CORE_INCOME_DEPENDENCE", 2025),
            ("NON_CORE_INCOME_DEPENDENCE", 2024),
            ("TAX_ANOMALY", 2023),
            ("CAPEX_DRIVEN_FCF", 2025),
            ("SBC_INTENSITY", 2025),
            ("SHARE_DILUTION", 2025),
            ("NEGATIVE_OPERATING_LEVERAGE", 2025),
            ("NEGATIVE_OPERATING_LEVERAGE", 2024),
            ("MARGIN_COMPRESSION", 2025),
        ]:
            self.assertIn(expected, self.codes)

    def test_02_no_false_positives(self):
        codes = {c for c, _ in self.codes}
        for absent in ["EARNINGS_QUALITY_DIVERGENCE", "WEAK_CASH_CONVERSION", "CHRONIC_ACCRUAL_DEFICIT",
                       "HIGH_ACCRUALS", "WORKING_CAPITAL_DETERIORATION", "UNDERINVESTMENT"]:
            self.assertNotIn(absent, codes)
        self.assertNotIn(("TAX_ANOMALY", 2025), self.codes)

    def test_03_severity_ordering_and_tax_benefit_is_high(self):
        ranks = {"high": 0, "medium": 1, "low": 2, "info": 3}
        severities = [ranks[f["severity"]] for f in self.audit["forensic_findings"]]
        self.assertEqual(severities, sorted(severities))
        tax = next(f for f in self.audit["forensic_findings"] if f["code"] == "TAX_ANOMALY")
        self.assertEqual(tax["severity"], "high")
        dilution = next(f for f in self.audit["forensic_findings"]
                        if f["code"] == "SHARE_DILUTION" and f["metric"] == "period_end_share_growth_pct")
        self.assertAlmostEqual(dilution["value"], 16.64, places=2)

    def test_04_capital_intensity_bridge(self):
        fy25 = self.audit["capital_intensity"][-1]
        self.assertEqual(fy25["fcf_change"], 2639.0)
        self.assertEqual(fy25["ocf_change"], -176.0)
        self.assertEqual(fy25["capex_change"], -2815.0)
        self.assertAlmostEqual(fy25["fcf_change_from_capex_pct"], 106.67, places=2)
        self.assertAlmostEqual(fy25["capex_to_depreciation"], 1.39, places=2)

    def test_05_earnings_quality_metrics(self):
        fy25 = self.audit["earnings_quality"][-1]
        self.assertEqual(fy25["non_operating_income"], 923.0)
        self.assertAlmostEqual(fy25["non_operating_to_operating_income_pct"], 21.19, places=2)
        self.assertAlmostEqual(fy25["sbc_to_ocf_pct"], 19.16, places=2)
        self.assertEqual(fy25["sbc_adjusted_fcf"], 3395.0)
        self.assertEqual(fy25["accruals"], -10892.0)  # consolidated NI 3,855 - OCF 14,747
        self.assertAlmostEqual(fy25["sloan_accruals_ratio_pct"], -8.38, places=2)
        fy23 = self.audit["earnings_quality"][0]
        self.assertAlmostEqual(fy23["deferred_tax_to_net_income_pct"], -42.34, places=2)

    def test_06_working_capital_and_cost_structure(self):
        wc = self.audit["working_capital"][-1]
        self.assertAlmostEqual(wc["dso_days"], 17.6, places=1)
        self.assertAlmostEqual(wc["dio_days"], 58.2, places=1)
        self.assertAlmostEqual(wc["dpo_days"], 62.8, places=1)
        cs = self.audit["cost_structure"][-1]
        self.assertAlmostEqual(cs["operating_expense_growth_pct"], 22.80, places=2)
        self.assertEqual(cs["operating_margin_change_bps"], -265.0)
        shares = self.audit["share_count_history"][-1]
        self.assertAlmostEqual(shares["period_end_share_growth_pct"], 16.64, places=2)

    def test_07_normalization_adjustments(self):
        audit = build_audit_from_inputs(_tsla_fy2025_inputs(), [
            NormalizationAdjustment(fiscal_year=2025, label="Automotive regulatory credits", amount=1993.0,
                                    direction="inflated_reported_earnings", affects="operating_income",
                                    rationale="Non-core credit sales"),
            NormalizationAdjustment(fiscal_year=2025, label="Restructuring and other", amount=494.0,
                                    direction="depressed_reported_earnings", affects="operating_income"),
        ])
        fy25 = audit["earnings_quality"][-1]
        self.assertEqual(fy25["operating_income_adjustments_total"], 1499.0)
        self.assertEqual(fy25["normalized_operating_income"], 2856.0)  # 4,355 - 1,993 + 494
        self.assertAlmostEqual(fy25["normalized_net_income"], 3794.0 - 1499.0 * (1 - 1423.0 / 5278.0), places=1)
        self.assertAlmostEqual(fy25["adjustments_pct_of_operating_income"], 57.11, places=2)
        materiality = [f for f in audit["forensic_findings"]
                       if f["metric"] == "normalization_adjustments_pct_of_operating_income"]
        self.assertEqual(len(materiality), 1)
        self.assertEqual(materiality[0]["severity"], "high")
        # Reported history is untouched by normalization.
        self.assertEqual(audit["multi_year_history"][-1]["operating_income"], 4355.0)

        with self.assertRaises(ValueError):  # magnitudes must be positive; direction carries the sign
            NormalizationAdjustment(fiscal_year=2025, label="Restructuring", amount=-494.0,
                                    direction="depressed_reported_earnings")

    def test_07b_restructuring_charge_raises_normalized_earnings(self):
        audit = build_audit_from_inputs(_tsla_fy2025_inputs(), [
            {"fiscal_year": 2025, "label": "Restructuring and other", "amount": 494.0,
             "direction": "depressed_reported_earnings"},
            {"fiscal_year": 2023, "label": "Valuation allowance release", "amount": 5927.0,
             "direction": "inflated_reported_earnings", "affects": "net_income"},
        ])
        self.assertEqual(audit["earnings_quality"][-1]["normalized_operating_income"], 4849.0)
        fy23 = audit["earnings_quality"][0]
        self.assertEqual(fy23["normalized_operating_income"], 8891.0)
        self.assertEqual(fy23["normalized_net_income"], 14997.0 - 5927.0)

    def test_07c_disallowed_adjustments_are_rejected_not_applied(self):
        audit = build_audit_from_inputs(_tsla_fy2025_inputs(), [
            {"fiscal_year": 2025, "label": "Non-operating income", "amount": 923.0,
             "direction": "inflated_reported_earnings", "affects": "net_income"},
            {"fiscal_year": 2025, "label": "Gain on investments", "amount": 923.0,
             "direction": "inflated_reported_earnings"},  # equals the aggregate subtotal
            {"fiscal_year": 2025, "label": "Research and development", "amount": 6411.0,
             "direction": "depressed_reported_earnings"},
            {"fiscal_year": 2019, "label": "Out of window", "amount": 1.0,
             "direction": "inflated_reported_earnings"},
            {"fiscal_year": 2025, "label": "Restructuring and other", "amount": 494.0,
             "direction": "depressed_reported_earnings"},
        ])
        rejected = audit["rejected_normalization_adjustments"]
        self.assertEqual(len(rejected), 4)
        self.assertTrue(all(r["rejection"] for r in rejected))
        fy25 = audit["earnings_quality"][-1]
        self.assertEqual([a["label"] for a in fy25["adjustments"]], ["Restructuring and other"])
        self.assertEqual(fy25["normalized_operating_income"], 4849.0)

    def test_07d_recurring_tax_provision_is_rejected_discrete_tax_events_pass(self):
        # Live AMZN run: the LLM "normalized" the full tax provision of every year as a tax benefit.
        audit = build_audit_from_inputs(_tsla_fy2025_inputs(), [
            {"fiscal_year": 2025, "label": "Income Tax Normalization", "amount": 1423.0,
             "direction": "inflated_reported_earnings", "affects": "net_income",
             "rationale": "Income tax benefit presented as positive; normalized to expense-positive."},
            {"fiscal_year": 2024, "label": "Effective tax rate normalization", "amount": 500.0,
             "direction": "depressed_reported_earnings", "affects": "net_income"},
            {"fiscal_year": 2024, "label": "Discrete item", "amount": 1837.0,  # equals the FY2024 provision
             "direction": "inflated_reported_earnings", "affects": "net_income"},
            {"fiscal_year": 2023, "label": "Income tax benefit", "amount": 5927.0,
             "direction": "inflated_reported_earnings", "affects": "net_income",
             "rationale": "Release of the valuation allowance on U.S. federal deferred tax assets."},
        ])
        rejected = audit["rejected_normalization_adjustments"]
        self.assertEqual(
            sorted(r["label"] for r in rejected),
            ["Discrete item", "Effective tax rate normalization", "Income Tax Normalization"],
        )
        self.assertIn("full income tax provision", next(r for r in rejected if r["label"] == "Discrete item")["rejection"])
        fy23, fy24, fy25 = audit["earnings_quality"]
        self.assertEqual([a["label"] for a in fy23["adjustments"]], ["Income tax benefit"])
        self.assertEqual(fy23["normalized_net_income"], 14997.0 - 5927.0)
        self.assertEqual(fy24["adjustments"], [])
        self.assertEqual(fy25["adjustments"], [])
        self.assertEqual(fy25["normalized_net_income"], 3794.0)

    def test_without_operating_income_the_operating_measures_are_n_a(self):
        inputs = _tsla_fy2025_inputs()
        for year in inputs["annual_financials"]:
            year.pop("operating_income")
            year.pop("operating_expenses", None)
        audit = build_audit_from_inputs(inputs)

        latest = audit["multi_year_history"][-1]
        self.assertIsNone(latest["operating_income"])
        self.assertIsNone(latest["operating_margin_pct"])
        self.assertIsNone(latest["operating_income_growth_pct"])
        self.assertEqual(latest["net_income"], 3794.0)
        quality = audit["earnings_quality"][-1]
        for field in ("normalized_operating_income", "normalized_operating_margin_pct", "non_operating_income",
                      "non_operating_to_operating_income_pct", "sbc_to_operating_income_pct"):
            self.assertIsNone(quality[field], field)
        returns = audit["profitability_and_return_ratios"]
        self.assertIsNone(returns["nopat"])
        self.assertIsNone(returns["roic_pct"])
        self.assertIsNotNone(returns["roe_pct"])
        self.assertIsNone(audit["solvency_and_liquidity_ratios"]["ebitda"])
        self.assertTrue(all(c["operating_margin_change_bps"] is None for c in audit["cost_structure"]))
        self.assertNotIn("MARGIN_COMPRESSION", {f["code"] for f in audit["forensic_findings"]})

    def test_an_unreadable_debt_line_is_unknown_debt_not_zero(self):
        inputs = _tsla_fy2025_inputs()
        inputs["balance_sheet"]["short_term_debt"] = None
        audit = build_audit_from_inputs(inputs)

        bs = audit["balance_sheet"]
        self.assertIsNone(bs["total_debt"])
        self.assertIsNone(bs["net_debt"])
        self.assertEqual(bs["unreadable_debt"], ["short_term_debt"])
        returns = audit["profitability_and_return_ratios"]
        self.assertIsNone(returns["invested_capital"])
        self.assertIsNone(returns["roic_pct"])
        self.assertEqual(returns["capital_basis"], "ending")
        self.assertIsNotNone(returns["roe_pct"])
        self.assertIsNone(audit["solvency_and_liquidity_ratios"]["total_debt_to_equity"])
        self.assertIn("total and net debt are unknown because short-term-debt could not be read",
                      code_summary(audit))

    def test_securities_left_out_of_liquid_cash_are_named(self):
        inputs = _tsla_fy2025_inputs()
        self.assertNotIn("leaves out", code_summary(build_audit_from_inputs(inputs)))
        inputs["balance_sheet"].update(uncounted_securities=[{"label": "Other investments", "amount": 80.0}],
                                       unread_noncontrolling_interests=True)
        audit = build_audit_from_inputs(inputs)
        self.assertIn("leaves out investments not read as marketable: Other investments ($80.0M).", code_summary(audit))
        words = describe_audit(audit)
        self.assertEqual((words["securities_left_out_of_liquid_cash"], words["noncontrolling_interests"]),
                         (["Other investments"], "not read"))

    def test_a_correction_cannot_fill_a_line_not_read_whole_or_touch_its_mark(self):
        inputs = _tsla_fy2025_inputs()
        inputs["balance_sheet"].update(uncounted_securities=[{"label": "Other investments", "amount": 80.0}],
                                       unread_noncontrolling_interests=True)
        inputs["balance_sheet"].pop("noncontrolling_interests", None)
        year = inputs["balance_sheet"]["fiscal_year"]
        fields = ("marketable_securities", "noncontrolling_interests", "uncounted_securities", "unread_noncontrolling_interests")
        result = apply_input_corrections(inputs, [
            InputCorrection(target="balance_sheet", fiscal_year=year, field=field, value=1.0, reason="row", source_chunk_id="bs")
            for field in fields])
        self.assertEqual((result["applied"], [r["field"] for r in result["rejected"]]), ([], list(fields)))

    def test_debt_read_without_its_split_gives_net_debt_and_returns(self):
        whole = build_audit_from_inputs(_tsla_fy2025_inputs())
        inputs = _tsla_fy2025_inputs()
        total = whole["balance_sheet"]["total_debt"]
        inputs["balance_sheet"].update(short_term_debt=None, long_term_debt=None, total_debt=total)
        audit = build_audit_from_inputs(inputs)

        for figure in ("total_debt", "net_debt", "net_cash_position"):
            self.assertEqual(audit["balance_sheet"][figure], whole["balance_sheet"][figure])
        self.assertEqual(audit["profitability_and_return_ratios"], whole["profitability_and_return_ratios"])
        self.assertNotIn("unknown", code_summary(audit))
        words = describe_audit(audit)
        self.assertEqual((words["unreadable_debt"], words["debt_split"]), ([], "unknown; total debt is known"))
        self.assertNotIn("debt_split", describe_audit(whole))

    def test_08_share_count_and_prior_balance_sheet_guards(self):
        inputs = _tsla_fy2025_inputs()
        inputs["prior_balance_sheet"]["fiscal_year"] = 2023
        with self.assertRaises(ValueError):
            build_audit_from_inputs(inputs)
        inputs = _tsla_fy2025_inputs()
        inputs["prior_balance_sheet"] = None
        ending = build_audit_from_inputs(inputs)
        self.assertEqual(ending["profitability_and_return_ratios"]["capital_basis"], "ending")


class TestUnreadBalanceSheetLines(unittest.TestCase):
    """A line that could not be read is unknown in the audit, the facts and the summary, never 0; the rest still runs."""

    def _audit(self, **unread):
        inputs = _tsla_fy2025_inputs()
        inputs["balance_sheet"].update(unread)
        return build_audit_from_inputs(inputs)

    def test_unknown_cash_leaves_net_debt_and_net_returns_unknown(self):
        full, audit = self._audit(), self._audit(cash_and_equivalents=None, marketable_securities=None)
        bs, returns = audit["balance_sheet"], audit["profitability_and_return_ratios"]
        self.assertEqual((bs["total_liquid_cash"], bs["net_debt"], bs["net_cash_position"]), (None, None, None))
        self.assertEqual(bs["total_debt"], full["balance_sheet"]["total_debt"])
        self.assertIsNone(returns["roic_pct"])
        self.assertIsNotNone(returns["roic_on_gross_capital_pct"])
        self.assertIsNotNone(returns["roe_pct"])
        self.assertEqual(audit["multi_year_history"], full["multi_year_history"])
        summary = code_summary(audit)
        self.assertIn("net debt are unknown because cash-and-equivalents could not be read or confirmed", summary)
        self.assertNotIn("cash_and_equivalents_FY2025", audit_facts(audit))

    def test_unknown_equity_is_not_zero_equity(self):
        full, audit = self._audit(), self._audit(stockholders_equity=None)
        returns = audit["profitability_and_return_ratios"]
        self.assertEqual(returns["equity_status"], "unknown_book_equity")
        self.assertEqual((returns["roe_pct"], returns["roic_pct"], returns["roic_on_gross_capital_pct"]), (None,) * 3)
        self.assertIsNone(audit["solvency_and_liquidity_ratios"]["total_debt_to_equity"])
        self.assertEqual(audit["balance_sheet"]["net_debt"], full["balance_sheet"]["net_debt"])
        self.assertNotIn("NEGATIVE_BOOK_EQUITY", {f["code"] for f in audit["forensic_findings"]})

    def test_unknown_share_counts_leave_no_valuation_share_count(self):
        full = self._audit()
        audit = self._audit(weighted_diluted_shares=None, period_end_shares_outstanding=None)
        self.assertEqual((audit["balance_sheet"]["valuation_shares_outstanding"], audit["balance_sheet"]["share_count_source"]),
                         (None, "unknown"))
        self.assertEqual(audit["profitability_and_return_ratios"], full["profitability_and_return_ratios"])

    def test_an_unread_balance_sheet_leaves_the_income_side_as_it_was(self):
        full = self._audit()
        audit = self._audit(cash_and_equivalents=None, marketable_securities=None, stockholders_equity=None,
                            short_term_debt=None, long_term_debt=None, weighted_diluted_shares=None,
                            period_end_shares_outstanding=None)
        for key in ("multi_year_history", "earnings_quality", "cost_structure", "capital_intensity"):
            self.assertEqual(audit[key], full[key])
        summary = code_summary(audit)
        self.assertIn("Liquid cash, total debt and net debt are unknown because cash-and-equivalents, short-term-debt, "
                      "long-term-debt could not be read", summary)

    def _audit_with_gap(self, field, offset):
        inputs = _tsla_fy2025_inputs()
        inputs["annual_financials"][offset][field] = None
        return build_audit_from_inputs(inputs)

    def test_an_unread_income_or_cash_flow_line_empties_only_what_needs_it(self):
        needs = {
            "net_income": {"net_income", "net_margin_pct", "fcf_conversion_pct"},
            "operating_cash_flow": {"operating_cash_flow", "free_cash_flow", "fcf_conversion_pct", "fcf_growth_pct"},
            "capital_expenditures": {"capital_expenditures", "free_cash_flow", "fcf_conversion_pct", "fcf_growth_pct"},
        }
        full = self._audit()["multi_year_history"]
        for field, emptied in needs.items():
            for offset in (-1, -2):  # the newest year, and the year before
                with self.subTest(field=field, year=offset):
                    audit = self._audit_with_gap(field, offset)
                    changed = {(y, k) for y, (before, after) in enumerate(zip(full, audit["multi_year_history"]))
                               for k in before if before[k] != after[k]}
                    gap_year = len(full) + offset
                    self.assertLessEqual({k for y, k in changed if y == gap_year}, emptied)
                    self.assertLessEqual({k for y, k in changed if y != gap_year}, {"fcf_growth_pct"})
                    self.assertTrue(all(audit["multi_year_history"][y][k] is None for y, k in changed))
                    self.assertEqual(audit["balance_sheet"], self._audit()["balance_sheet"])
                    if offset == -1:
                        self.assertIn("n/a", code_summary(audit))

    def test_no_income_or_cash_flow_line_but_revenue_still_gives_an_audit(self):
        inputs = _tsla_fy2025_inputs()
        inputs["annual_financials"] = [{"fiscal_year": y["fiscal_year"], "revenue": y["revenue"]}
                                       for y in inputs["annual_financials"]]
        audit = build_audit_from_inputs(inputs)
        latest = audit["multi_year_history"][-1]
        self.assertIsNotNone(latest["revenue_growth_pct"])
        self.assertEqual((latest["net_income"], latest["free_cash_flow"]), (None, None))
        self.assertIsNone(audit["profitability_and_return_ratios"]["roe_pct"])
        self.assertIsNotNone(audit["balance_sheet"]["net_debt"])

    def test_an_unread_prior_line_uses_ending_capital(self):
        inputs = _tsla_fy2025_inputs()
        inputs["prior_balance_sheet"]["cash_and_equivalents"] = None
        returns = build_audit_from_inputs(inputs)["profitability_and_return_ratios"]
        self.assertEqual(returns["capital_basis"], "ending")
        self.assertIsNotNone(returns["roic_pct"])


if __name__ == "__main__":
    unittest.main()
