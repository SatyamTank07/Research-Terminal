"""The no-debt draw: which companyfacts count as tagging no debt at the latest 10-K's year-end."""

import unittest

from evals.no_debt_line_draw import tags_no_debt


def facts(debt=None, latest=2025, end="2025-12-31", prior_end="2024-12-31"):
    balance = lambda fy, day, val=1.0: {"form": "10-K", "fy": fy, "end": day, "val": val}
    out = {"NetIncomeLoss": {"units": {"USD": [dict(balance(latest, end), start="2025-01-01")]}},
           "Liabilities": {"units": {"USD": [balance(latest, end), balance(latest, prior_end)]}}}
    for concept, entries in (debt or {}).items():
        out[concept] = {"units": {"USD": [balance(latest, day, val) for day, val in entries]}}
    return out


class TagsNoDebtTests(unittest.TestCase):
    def test_no_debt_balance_at_the_year_end_qualifies(self):
        self.assertTrue(tags_no_debt(facts()))

    def test_a_debt_balance_at_the_year_end_does_not(self):
        self.assertFalse(tags_no_debt(facts({"LongTermDebtNoncurrent": [("2025-12-31", 500.0)]})))
        self.assertFalse(tags_no_debt(facts({"DebtInstrumentCarryingAmount": [("2025-12-31", 20.0)]})))

    def test_zero_debt_or_debt_repaid_before_the_year_end_still_qualifies(self):
        self.assertTrue(tags_no_debt(facts({"LongTermDebt": [("2025-12-31", 0.0), ("2024-12-31", 300.0)]})))

    def test_the_year_end_is_where_the_year_of_net_income_ends_not_a_later_balance(self):
        # A balance dated after the year-end (a subsequent event) must not move the date the debt is looked for.
        company = facts({"LongTermDebtNoncurrent": [("2025-12-31", 500.0)]})
        company["Liabilities"]["units"]["USD"].append({"form": "10-K", "fy": 2025, "end": "2026-01-31", "val": 1.0})
        self.assertFalse(tags_no_debt(company))

    def test_a_company_without_10k_facts_is_not_picked(self):
        self.assertFalse(tags_no_debt({}))


if __name__ == "__main__":
    unittest.main()
