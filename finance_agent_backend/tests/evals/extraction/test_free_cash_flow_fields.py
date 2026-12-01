"""The free-cash-flow answer keys (evals/extraction/free_cash_flow/fields.py)."""

import unittest

from evals.extraction.free_cash_flow.fields import OPERATING_INCOME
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


if __name__ == "__main__":
    unittest.main()
