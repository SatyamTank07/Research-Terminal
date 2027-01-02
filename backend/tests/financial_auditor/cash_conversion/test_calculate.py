"""Cash conversion: accruals, the Sloan ratio, FCF conversion and stock-based compensation."""

import unittest

from app.agents.specialized.financial_auditor.context.audit_inputs import AnnualFinancialInput
from app.agents.specialized.financial_auditor.modules.cash_conversion import (
    measure_cash_conversion,
    screen_cash_conversion,
)
from app.agents.specialized.financial_auditor.modules.financial_history import build_financial_history


def _year(fy, ni=15.0, ocf=25.0, capex=5.0, ebit=20.0, sbc=None, total_assets=None, ni_total=None):
    return AnnualFinancialInput(fiscal_year=fy, revenue=100.0, operating_income=ebit, net_income=ni,
                                operating_cash_flow=ocf, capital_expenditures=capex, stock_based_compensation=sbc,
                                total_assets=total_assets, net_income_total=ni_total)


def _audit(years, prior_total_assets=None):
    history = build_financial_history(years)
    rows = measure_cash_conversion(years, history, prior_total_assets)
    return rows, screen_cash_conversion(history, rows)


class TestCashConversion(unittest.TestCase):
    def test_accruals_use_consolidated_net_income_and_average_total_assets(self):
        rows, _ = _audit([_year(2025, ni=15.0, ni_total=17.0, ocf=5.0, total_assets=110.0)], prior_total_assets=90.0)
        self.assertEqual(rows[0].accruals, 12.0)
        self.assertEqual(rows[0].sloan_accruals_ratio_pct, 12.0)

    def test_sbc_adjusted_fcf_subtracts_sbc_from_fcf(self):
        rows, _ = _audit([_year(2025, ocf=25.0, capex=5.0, sbc=4.0)])
        self.assertEqual((rows[0].sbc_adjusted_fcf, rows[0].sbc_to_ocf_pct), (16.0, 16.0))

    def test_a_finding_on_every_year_is_not_raised_when_a_year_is_unread(self):
        weak = [_year(fy, ni=30.0, ocf=20.0, capex=15.0) for fy in (2023, 2024, 2025)]
        self.assertLessEqual({"WEAK_CASH_CONVERSION", "CHRONIC_ACCRUAL_DEFICIT"}, {f.code for f in _audit(weak)[1]})
        for field in ("net_income", "operating_cash_flow"):
            unread = [*weak[:1], weak[1].model_copy(update={field: None}), weak[2]]
            self.assertEqual({f.code for f in _audit(unread)[1]} & {"WEAK_CASH_CONVERSION", "CHRONIC_ACCRUAL_DEFICIT"}, set())

    def test_sbc_intensity_stands_without_a_known_free_cash_flow(self):
        _, findings = _audit([_year(2025, sbc=20.0).model_copy(update={"capital_expenditures": None})])
        message = next(f.message for f in findings if f.code == "SBC_INTENSITY")
        self.assertTrue(message.endswith("of operating income."), message)

    def test_sbc_intensity_names_no_share_of_an_unknown_operating_income(self):
        for ebit in (None, -2.0):
            _, findings = _audit([_year(2025, sbc=20.0).model_copy(update={"operating_income": ebit})])
            message = next(f.message for f in findings if f.code == "SBC_INTENSITY")
            self.assertIn("of operating cash flow", message)
            self.assertNotIn("operating income", message)

    def test_sbc_ratios_are_suppressed_when_the_base_is_not_positive(self):
        rows, _ = _audit([_year(2025, ocf=-5.0, ebit=-2.0, sbc=4.0)])
        self.assertIsNone(rows[0].sbc_to_ocf_pct)
        self.assertIsNone(rows[0].sbc_to_operating_income_pct)


class TestCashConversionScreens(unittest.TestCase):
    def test_net_income_up_while_ocf_falls_is_an_earnings_quality_divergence(self):
        _, findings = _audit([_year(2024, ni=10.0, ocf=30.0), _year(2025, ni=12.0, ocf=6.0)])
        self.assertIn(("EARNINGS_QUALITY_DIVERGENCE", "high"), {(f.code, f.severity) for f in findings})
        message = next(f.message for f in findings if f.code == "EARNINGS_QUALITY_DIVERGENCE")
        self.assertIn("Net income increased by +20.00%", message)
        self.assertIn("$6.0M, 50% of net income)", message)

    def test_ocf_below_net_income_every_year_is_a_chronic_accrual_deficit(self):
        _, findings = _audit([_year(2024, ni=20.0, ocf=15.0, capex=1.0), _year(2025, ni=20.0, ocf=15.0, capex=1.0)])
        self.assertIn("CHRONIC_ACCRUAL_DEFICIT", {f.code for f in findings})

    def _cash_codes(self, *years):
        return {f.code for f in _audit(list(years))[1]} & {
            "EARNINGS_QUALITY_DIVERGENCE", "CHRONIC_ACCRUAL_DEFICIT", "HIGH_ACCRUALS"}

    def test_cash_that_still_backs_the_profit_raises_none_of_the_three_cash_findings(self):
        # exactly 80% of profit is still backed; just under it is not
        before = _year(2024, ni=90.0, ocf=85.0, total_assets=100.0)
        self.assertEqual(self._cash_codes(before, _year(2025, ni=100.0, ocf=80.0, total_assets=100.0)), set())
        self.assertEqual(self._cash_codes(before, _year(2025, ni=100.0, ocf=79.0, total_assets=100.0)),
                         {"EARNINGS_QUALITY_DIVERGENCE", "HIGH_ACCRUALS"})

    def test_the_chronic_deficit_is_sized_over_all_years_together(self):
        weak_then_fine = (_year(2024, ni=100.0, ocf=70.0), _year(2025, ni=100.0, ocf=95.0))
        self.assertNotIn("CHRONIC_ACCRUAL_DEFICIT", self._cash_codes(*weak_then_fine))  # 82.5% together
        weaker = (_year(2024, ni=100.0, ocf=60.0), _year(2025, ni=100.0, ocf=95.0))
        self.assertIn("CHRONIC_ACCRUAL_DEFICIT", self._cash_codes(*weaker))  # 77.5% together
        message = next(f.message for f in _audit(list(weaker))[1] if f.code == "CHRONIC_ACCRUAL_DEFICIT")
        self.assertIn("78% of net income", message)

    def test_a_loss_is_compared_by_size_and_never_shown_as_a_share(self):
        # a smaller loss that burns far more cash than it reports is a divergence; burning about the loss is not
        for ocf, expected in ((-90.0, {"EARNINGS_QUALITY_DIVERGENCE", "CHRONIC_ACCRUAL_DEFICIT"}), (-55.0, set())):
            years = [_year(2024, ni=-52.0, ocf=-53.0), _year(2025, ni=-50.0, ocf=ocf)]
            self.assertEqual(self._cash_codes(*years), expected)
            self.assertFalse([f.message for f in _audit(years)[1] if "% of net income" in f.message])
        turned = (_year(2024, ni=-90.0, ocf=150.0), _year(2025, ni=70.0, ocf=140.0))  # loss to profit, well backed
        self.assertEqual(self._cash_codes(*turned), set())

    def test_an_unread_line_raises_none_of_the_three_cash_findings(self):
        years = [_year(fy, ni=ni, ocf=ocf, total_assets=100.0) for fy, ni, ocf in ((2024, 50.0, 30.0), (2025, 60.0, 20.0))]
        self.assertEqual(len(self._cash_codes(*years)), 3)
        for field in ("net_income", "operating_cash_flow"):
            unread = years[1].model_copy(update={field: None})
            self.assertEqual(self._cash_codes(years[0].model_copy(update={"total_assets": None}), unread), set(), field)

    def test_fcf_below_70_percent_of_profits_every_year_is_weak_cash_conversion(self):
        _, findings = _audit([_year(2024, ni=20.0, ocf=25.0, capex=12.0), _year(2025, ni=20.0, ocf=25.0, capex=12.0)])
        weak = [f for f in findings if f.code == "WEAK_CASH_CONVERSION"]
        self.assertEqual(weak[0].value, 65.0)

    def test_sbc_above_15_percent_of_ocf_is_sbc_intensity(self):
        _, findings = _audit([_year(2025, sbc=4.0)])
        self.assertEqual([f.code for f in findings], ["SBC_INTENSITY"])

    def test_a_sloan_ratio_above_10_percent_is_high_accruals(self):
        _, findings = _audit([_year(2025, ni=15.0, ocf=4.0, capex=1.0, total_assets=100.0)])
        self.assertIn("HIGH_ACCRUALS", {f.code for f in findings})

    def test_cash_backed_profits_raise_nothing(self):
        self.assertEqual(_audit([_year(2024), _year(2025)])[1], [])


if __name__ == "__main__":
    unittest.main()
