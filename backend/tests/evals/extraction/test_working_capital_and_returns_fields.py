"""The working-capital and returns answer keys (evals/extraction/working_capital_and_returns/fields.py)."""

import unittest

from evals.extraction.sec_xbrl import sec_answer
from evals.extraction.working_capital_and_returns.fields import (
    ACCOUNTS_PAYABLE,
    ACCOUNTS_RECEIVABLE,
    CURRENT_ASSETS,
    CURRENT_LIABILITIES,
    INTEREST_EXPENSE,
    INVENTORIES,
    NET_INCOME,
    NET_INCOME_TOTAL,
    STOCKHOLDERS_EQUITY,
    TOTAL_ASSETS,
)

PERIOD_END = "2025-12-31"


def _annual(val):
    return {"val": val, "start": "2025-01-01", "end": PERIOD_END, "form": "10-K", "filed": "2026-02-01", "accn": "a"}


def _us_gaap(**facts_by_tag):
    return {tag: {"units": {"USD": [_annual(val)]}} for tag, val in facts_by_tag.items()}


def _balance_sheet(**facts_by_tag):
    """Balances on the year-end date: no start date."""
    fact = lambda val: {"val": val, "end": PERIOD_END, "form": "10-K", "filed": "2026-02-01", "accn": "a"}
    return {tag: {"units": {"USD": [fact(val)]}} for tag, val in facts_by_tag.items()}


# TSLA FY2025: 61 of the 3,855 consolidated net income belongs to the subsidiaries' outside owners.
TSLA_NET_INCOME = _us_gaap(
    NetIncomeLoss=3_794_000_000,
    ProfitLoss=3_855_000_000,
    NetIncomeLossAttributableToNoncontrollingInterest=61_000_000,
)


class NetIncomeAnswerKeyTests(unittest.TestCase):
    def test_reads_the_parent_share(self):
        self.assertEqual(sec_answer(TSLA_NET_INCOME, NET_INCOME, PERIOD_END).value, 3_794.0)

    def test_not_the_eps_line_after_preferred_dividends(self):
        us_gaap = _us_gaap(NetIncomeLossAvailableToCommonStockholdersBasic=3_700_000_000)

        self.assertIsNone(sec_answer(us_gaap, NET_INCOME, PERIOD_END))

    def test_a_net_loss_stays_negative(self):
        self.assertEqual(sec_answer(_us_gaap(NetIncomeLoss=-862_000_000), NET_INCOME, PERIOD_END).value, -862.0)


class NetIncomeTotalAnswerKeyTests(unittest.TestCase):
    def test_reads_the_consolidated_total_including_noncontrolling_interests(self):
        answer = sec_answer(TSLA_NET_INCOME, NET_INCOME_TOTAL, PERIOD_END)

        self.assertEqual(answer.value, 3_855.0)
        self.assertEqual(answer.terms[0][1].tag, "ProfitLoss")

    def test_a_filer_without_noncontrolling_interests_files_only_the_parent_line(self):
        # AAPL FY2025 files no `ProfitLoss`: its consolidated and parent net income are the same 112,010.
        us_gaap = _us_gaap(NetIncomeLoss=112_010_000_000)

        self.assertEqual(sec_answer(us_gaap, NET_INCOME_TOTAL, PERIOD_END).value, 112_010.0)

    def test_our_values_are_the_two_auditor_net_incomes(self):
        extracted = {"net_income": 3_794.0, "net_income_total": 3_855.0, "net_income_attributable": 3_794.0}

        self.assertEqual(NET_INCOME.our_value(extracted), 3_794.0)
        self.assertEqual(NET_INCOME_TOTAL.our_value(extracted), 3_855.0)


class AccountsReceivableAnswerKeyTests(unittest.TestCase):
    def test_reads_trade_receivables_not_vendor_non_trade_ones(self):
        # AAPL FY2025 prints vendor non-trade receivables (owed by its contract manufacturers) as their own line.
        us_gaap = _balance_sheet(AccountsReceivableNetCurrent=39_777_000_000, NontradeReceivablesCurrent=33_180_000_000)

        self.assertEqual(sec_answer(us_gaap, ACCOUNTS_RECEIVABLE, PERIOD_END).value, 39_777.0)

    def test_a_year_long_fact_is_not_a_balance(self):
        self.assertIsNone(sec_answer(_us_gaap(AccountsReceivableNetCurrent=39_777_000_000), ACCOUNTS_RECEIVABLE, PERIOD_END))


class InventoriesAnswerKeyTests(unittest.TestCase):
    def test_reads_the_net_total_not_its_stages(self):
        # TSLA FY2025: raw materials, work in process and finished goods add up to the 12,392 printed total.
        us_gaap = _balance_sheet(
            InventoryNet=12_392_000_000,
            InventoryFinishedGoodsNetOfReserves=4_849_000_000,
            InventoryRawMaterialsNetOfReserves=4_522_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, INVENTORIES, PERIOD_END).value, 12_392.0)

    def test_no_inventory_tag_is_no_key_not_zero(self):
        us_gaap = _balance_sheet(AssetsCurrent=50_000_000_000)

        self.assertIsNone(sec_answer(us_gaap, INVENTORIES, PERIOD_END))
        self.assertIsNone(INVENTORIES.our_value({"current_assets": 50_000.0}))


class AccountsPayableAnswerKeyTests(unittest.TestCase):
    def test_reads_trade_payables_not_accrued_liabilities(self):
        # AMZN FY2025 prints accrued expenses (75,520) as their own line.
        us_gaap = _balance_sheet(AccountsPayableCurrent=121_909_000_000, AccruedLiabilitiesCurrent=75_520_000_000)

        self.assertEqual(sec_answer(us_gaap, ACCOUNTS_PAYABLE, PERIOD_END).value, 121_909.0)

    def test_the_combined_line_only_when_nothing_narrower_is_filed(self):
        combined_only = _balance_sheet(AccountsPayableAndAccruedLiabilitiesCurrent=9_000_000_000)
        both = _balance_sheet(
            AccountsPayableTradeCurrent=4_000_000_000, AccountsPayableAndAccruedLiabilitiesCurrent=9_000_000_000
        )

        self.assertEqual(sec_answer(combined_only, ACCOUNTS_PAYABLE, PERIOD_END).value, 9_000.0)
        self.assertEqual(sec_answer(both, ACCOUNTS_PAYABLE, PERIOD_END).value, 4_000.0)


class BalanceSheetTotalsAnswerKeyTests(unittest.TestCase):
    def test_reads_the_printed_totals(self):
        # NVDA FY2026.
        us_gaap = _balance_sheet(
            AssetsCurrent=125_605_000_000, LiabilitiesCurrent=32_163_000_000, Assets=206_803_000_000,
            LiabilitiesAndStockholdersEquity=206_803_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, CURRENT_ASSETS, PERIOD_END).value, 125_605.0)
        self.assertEqual(sec_answer(us_gaap, CURRENT_LIABILITIES, PERIOD_END).value, 32_163.0)
        self.assertEqual(sec_answer(us_gaap, TOTAL_ASSETS, PERIOD_END).value, 206_803.0)


class StockholdersEquityAnswerKeyTests(unittest.TestCase):
    def test_reads_the_parent_equity_not_the_total_with_noncontrolling_interests(self):
        # TSLA FY2025: 670 of noncontrolling interests sit between the two totals.
        us_gaap = _balance_sheet(
            StockholdersEquity=82_137_000_000,
            StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=82_807_000_000,
        )

        self.assertEqual(sec_answer(us_gaap, STOCKHOLDERS_EQUITY, PERIOD_END).value, 82_137.0)

    def test_only_the_total_with_noncontrolling_interests_is_no_key(self):
        us_gaap = _balance_sheet(StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=82_807_000_000)

        self.assertIsNone(sec_answer(us_gaap, STOCKHOLDERS_EQUITY, PERIOD_END))

    def test_a_stockholders_deficit_stays_negative(self):
        answer = sec_answer(_balance_sheet(StockholdersEquity=-3_000_000_000), STOCKHOLDERS_EQUITY, PERIOD_END)

        self.assertEqual(answer.value, -3_000.0)


class InterestExpenseAnswerKeyTests(unittest.TestCase):
    def test_reads_gross_interest_not_interest_income_or_cash_paid(self):
        # TSLA FY2025 expensed 338 and paid 292 in cash; it also earned 1,680 of interest income.
        us_gaap = _us_gaap(
            InterestExpenseNonoperating=338_000_000, InterestPaidNet=292_000_000, InvestmentIncomeInterest=1_680_000_000
        )

        self.assertEqual(sec_answer(us_gaap, INTEREST_EXPENSE, PERIOD_END).value, 338.0)

    def test_net_interest_alone_is_no_key(self):
        # AAPL FY2025 tags only "other income (expense), net" (-321); net interest nets income against expense.
        us_gaap = _us_gaap(NonoperatingIncomeExpense=-321_000_000, InterestIncomeExpenseNonoperatingNet=1_000_000_000)

        self.assertIsNone(sec_answer(us_gaap, INTEREST_EXPENSE, PERIOD_END))

    def test_the_plain_tag_wins(self):
        us_gaap = _us_gaap(InterestExpense=500_000_000, InterestExpenseDebt=450_000_000)

        self.assertEqual(sec_answer(us_gaap, INTEREST_EXPENSE, PERIOD_END).value, 500.0)


if __name__ == "__main__":
    unittest.main()
