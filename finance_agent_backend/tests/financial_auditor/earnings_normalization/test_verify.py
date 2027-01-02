"""One-off screen: only discrete, non-recurring items in the audit window are accepted."""

import unittest

from app.agents.specialized.financial_auditor.context.audit_inputs import AnnualFinancialInput
from app.agents.specialized.financial_auditor.modules.earnings_normalization import (
    NormalizationAdjustment,
    screen_cited_adjustments,
    screen_normalization_adjustments,
)

YEAR = AnnualFinancialInput(fiscal_year=2025, revenue=500.0, operating_income=100.0, net_income=88.0,
                            operating_cash_flow=90.0, capital_expenditures=10.0, pretax_income=110.0,
                            income_tax_expense=22.0)


def _screen(label, amount=5.0, fy=2025, rationale=None, **more):
    adj = NormalizationAdjustment(fiscal_year=fy, label=label, amount=amount, direction="depressed_reported_earnings",
                                  rationale=rationale, **more)
    return screen_normalization_adjustments([YEAR], [adj])


class TestScreenNormalizationAdjustments(unittest.TestCase):
    def test_a_discrete_charge_is_accepted(self):
        self.assertEqual(len(_screen("Goodwill impairment")["accepted"]), 1)

    def test_a_year_outside_the_window_is_rejected(self):
        self.assertIn("outside the audited window", _screen("Impairment", fy=2019)["rejected"][0]["rejection"])

    def test_aggregate_other_income_is_rejected(self):
        self.assertIn("aggregate non-operating", _screen("Other income, net")["rejected"][0]["rejection"])

    def test_recurring_operating_costs_are_rejected(self):
        self.assertIn("recurring operating cost", _screen("Stock-based compensation")["rejected"][0]["rejection"])

    def test_the_recurring_tax_provision_is_rejected_but_a_valuation_allowance_release_passes(self):
        self.assertEqual(len(_screen("Income tax expense")["rejected"]), 1)
        self.assertEqual(len(_screen("Tax benefit", rationale="valuation allowance release")["accepted"]), 1)

    def test_a_listed_amount_is_known_by_its_tag_and_not_by_its_words(self):
        for label in ("Non-U.S. tax ruling", "Other income from a sale"):
            self.assertEqual(len(_screen(label)["rejected"]), 1, label)
            self.assertEqual(len(_screen(label, listed=True)["accepted"]), 1, label)

    def test_an_amount_equal_to_the_whole_non_operating_subtotal_is_rejected(self):
        self.assertIn("non-operating income subtotal", _screen("Gain on sale", amount=10.0)["rejected"][0]["rejection"])

    def test_a_listed_amount_may_happen_to_equal_the_tax_or_the_non_operating_subtotal(self):
        for amount in (YEAR.income_tax_expense, YEAR.pretax_income - YEAR.operating_income):
            self.assertEqual(len(_screen("Goodwill impairment", amount=amount)["rejected"]), 1, amount)
            self.assertEqual(len(_screen("Goodwill impairment", amount=amount, listed=True)["accepted"]), 1, amount)


class TestScreenCitedAdjustments(unittest.TestCase):
    POOL = {"credits": "| Automotive regulatory credits | 1,993 | 2,763 | 1,790 |"}

    def _adjustment(self, amount, chunk):
        return NormalizationAdjustment(fiscal_year=2025, label="Automotive regulatory credits", amount=amount,
                                       direction="inflated_reported_earnings", source_chunk_id=chunk)

    def test_an_amount_printed_in_the_cited_table_is_accepted(self):
        accepted, rejected = screen_cited_adjustments([self._adjustment(1993.0, "credits")], self.POOL)
        self.assertEqual((len(accepted), rejected), (1, []))

    def test_an_amount_the_cited_table_does_not_print_is_rejected(self):
        _, rejected = screen_cited_adjustments([self._adjustment(2000.0, "credits")], self.POOL)
        self.assertIn("is not printed in the cited table credits", rejected[0]["rejection"])

    def test_an_uncited_adjustment_is_rejected(self):
        _, rejected = screen_cited_adjustments([self._adjustment(1993.0, None)], self.POOL)
        self.assertEqual(rejected[0]["rejection"], "no source table cited")

if __name__ == "__main__":
    unittest.main()
