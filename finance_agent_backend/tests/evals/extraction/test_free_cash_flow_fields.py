"""The free-cash-flow answer keys (evals/extraction/free_cash_flow/fields.py)."""

import unittest

from evals.extraction.free_cash_flow.fields import (
    CAPITAL_EXPENDITURES,
    DEPRECIATION_AMORTIZATION,
    INCOME_TAX_EXPENSE,
    OPERATING_CASH_FLOW,
    OPERATING_INCOME,
    PRETAX_INCOME,
    STOCK_BASED_COMPENSATION,
)
from evals.extraction.sec_xbrl import sec_answer

PERIOD_END = "2025-12-31"


def _annual(val):
    return {"val": val, "start": "2025-01-01", "end": PERIOD_END, "form": "10-K", "filed": "2026-02-01", "accn": "a"}


def _us_gaap(**facts_by_tag):
    return {tag: {"units": {"USD": [_annual(val)]}} for tag, val in facts_by_tag.items()}


class OperatingIncomeAnswerKeyTests(unittest.TestCase):
    def test_reads_the_consolidated_operating_income(self):
        # TSLA FY2025; a segment total is filed alongside and must not be picked.
        us_gaap = _us_gaap(OperatingIncomeLoss=4_355_000_000, SegmentReportingSegmentOperatingProfitLoss=9_999_000_000)

        answer = sec_answer(us_gaap, OPERATING_INCOME, PERIOD_END)

        self.assertEqual(answer.value, 4_355.0)
        self.assertEqual(answer.terms[0][1].tag, "OperatingIncomeLoss")

    def test_an_operating_loss_stays_negative(self):
        answer = sec_answer(_us_gaap(OperatingIncomeLoss=-1_200_000_000), OPERATING_INCOME, PERIOD_END)

        self.assertEqual(answer.value, -1_200.0)

    def test_only_a_segment_figure_is_no_key(self):
        us_gaap = _us_gaap(SegmentReportingInformationOperatingIncomeLoss=158_063_000_000)

        self.assertIsNone(sec_answer(us_gaap, OPERATING_INCOME, PERIOD_END))

    def test_our_value_is_the_auditor_operating_income(self):
        self.assertEqual(OPERATING_INCOME.our_value({"operating_income": 133_050.0, "revenue": 416_161.0}), 133_050.0)
        self.assertIsNone(OPERATING_INCOME.our_value({"revenue": 416_161.0}))


class PretaxIncomeAnswerKeyTests(unittest.TestCase):
    def test_reads_the_plain_pretax_line(self):
        # NVDA FY2026; the Domestic / Foreign split is filed too and must not be picked.
        us_gaap = _us_gaap(
            IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest=141_450_000_000,
            IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic=123_181_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, PRETAX_INCOME, PERIOD_END).value, 141_450.0)

    def test_pretax_before_equity_method_income_when_that_sits_below_the_tax_line(self):
        # AMZN FY2025: equity-method activity (-554) is reported after tax, so pretax excludes it.
        us_gaap = _us_gaap(
            IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments=97_311_000_000,
            IncomeLossFromEquityMethodInvestments=-554_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, PRETAX_INCOME, PERIOD_END).value, 97_311.0)

    def test_the_printed_line_wins_when_both_are_tagged(self):
        # A filer with equity-method income above the tax line may also tag the subtotal before it.
        us_gaap = _us_gaap(
            IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest=1_050_000_000,
            IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments=1_000_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, PRETAX_INCOME, PERIOD_END).value, 1_050.0)


class IncomeTaxAnswerKeyTests(unittest.TestCase):
    def test_reads_the_income_statement_tax_not_cash_paid_or_its_parts(self):
        # AAPL FY2025 paid 43,400 in cash against a 20,719 expense.
        us_gaap = _us_gaap(
            IncomeTaxExpenseBenefit=20_719_000_000,
            IncomeTaxesPaidNet=43_400_000_000,
            CurrentIncomeTaxExpenseBenefit=21_000_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, INCOME_TAX_EXPENSE, PERIOD_END).value, 20_719.0)

    def test_a_tax_benefit_stays_negative(self):
        # TSLA FY2023 released its valuation allowance: a 5,001 benefit.
        answer = sec_answer(_us_gaap(IncomeTaxExpenseBenefit=-5_001_000_000), INCOME_TAX_EXPENSE, PERIOD_END)

        self.assertEqual(answer.value, -5_001.0)


class DepreciationAmortizationAnswerKeyTests(unittest.TestCase):
    def test_reads_the_total_not_its_parts(self):
        # AMZN FY2025: the total includes content, lease-asset and intangible amortization.
        us_gaap = _us_gaap(
            DepreciationDepletionAndAmortization=65_756_000_000,
            Depreciation=41_860_000_000,
            AmortizationOfIntangibleAssets=817_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, DEPRECIATION_AMORTIZATION, PERIOD_END).value, 65_756.0)

    def test_falls_back_to_another_total_tag(self):
        us_gaap = _us_gaap(DepreciationAndAmortization=2_843_000_000)

        self.assertEqual(sec_answer(us_gaap, DEPRECIATION_AMORTIZATION, PERIOD_END).value, 2_843.0)

    def test_depreciation_alone_is_no_key(self):
        # TSLA FY2025 tags only PP&E depreciation (5,030) against a 6,148 D&A-and-impairment line.
        us_gaap = _us_gaap(Depreciation=5_030_000_000, FinanceLeaseRightOfUseAssetAmortization=118_000_000)

        self.assertIsNone(sec_answer(us_gaap, DEPRECIATION_AMORTIZATION, PERIOD_END))


class CapitalExpendituresAnswerKeyTests(unittest.TestCase):
    def test_reads_gross_pp_and_e_purchases(self):
        # TSLA FY2025; finance-lease principal payments are not CapEx.
        us_gaap = _us_gaap(PaymentsToAcquirePropertyPlantAndEquipment=8_527_000_000, FinanceLeasePrincipalPayments=104_000_000)

        self.assertEqual(sec_answer(us_gaap, CAPITAL_EXPENDITURES, PERIOD_END).value, 8_527.0)

    def test_falls_back_to_the_productive_assets_line(self):
        # AMZN FY2025: the 27,000 of CapEx accrued but not yet paid is not cash spent.
        us_gaap = _us_gaap(
            PaymentsToAcquireProductiveAssets=131_819_000_000,
            CapitalExpendituresIncurredButNotYetPaid=27_000_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, CAPITAL_EXPENDITURES, PERIOD_END).value, 131_819.0)


class OperatingCashFlowAnswerKeyTests(unittest.TestCase):
    def test_the_total_wins_over_continuing_operations(self):
        # A filer with discontinued operations tags both; the printed total includes them.
        us_gaap = _us_gaap(
            NetCashProvidedByUsedInOperatingActivities=10_500_000_000,
            NetCashProvidedByUsedInOperatingActivitiesContinuingOperations=10_000_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, OPERATING_CASH_FLOW, PERIOD_END).value, 10_500.0)

    def test_falls_back_to_continuing_operations(self):
        us_gaap = _us_gaap(NetCashProvidedByUsedInOperatingActivitiesContinuingOperations=10_000_000_000)

        self.assertEqual(sec_answer(us_gaap, OPERATING_CASH_FLOW, PERIOD_END).value, 10_000.0)

    def test_cash_burn_stays_negative(self):
        answer = sec_answer(_us_gaap(NetCashProvidedByUsedInOperatingActivities=-750_000_000), OPERATING_CASH_FLOW, PERIOD_END)

        self.assertEqual(answer.value, -750.0)


class StockBasedCompensationAnswerKeyTests(unittest.TestCase):
    def test_the_cash_flow_add_back_wins_over_the_footnote_expense(self):
        # NVDA FY2026; tax withheld on vested shares (7,948) is a financing payment, not SBC.
        us_gaap = _us_gaap(
            ShareBasedCompensation=6_386_000_000,
            AllocatedShareBasedCompensationExpense=6_400_000_000,
            PaymentsRelatedToTaxWithholdingForShareBasedCompensation=7_948_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, STOCK_BASED_COMPENSATION, PERIOD_END).value, 6_386.0)

    def test_falls_back_to_the_footnote_expense(self):
        us_gaap = _us_gaap(AllocatedShareBasedCompensationExpense=2_825_000_000)

        self.assertEqual(sec_answer(us_gaap, STOCK_BASED_COMPENSATION, PERIOD_END).value, 2_825.0)


if __name__ == "__main__":
    unittest.main()
