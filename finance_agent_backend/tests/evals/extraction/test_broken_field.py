"""The break-one-line check on made-up runs: what it breaks, and how it grades what came of it."""

import copy
import unittest
from unittest.mock import patch

from app.agents.specialized.financial_auditor.context import build_statement_grids, extract_audit_inputs
from app.agents.specialized.financial_auditor.context.audit_inputs import UncountedSecurities
from evals.extraction import broken_field
from evals.extraction.broken_field import MISSING, NAMES_MISSING, SHARE_COUNT, X1000, ZERO, Report, break_line, changed_figures, grade
from tests.forecast_fixtures import make_aapl_audit
from tests.statement_fixtures import tsla_payloads


def _report(audit):
    return Report(outputs={"financial_audit": audit})


def _named(audit, line):
    audit.data_quality.missing_fields.append(f"FY{audit.balance_sheet.fiscal_year}.{line}")
    return audit


class TestBreakLine(unittest.TestCase):
    def setUp(self):
        self.whole = extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025])

    def test_each_breakage_touches_the_latest_year_of_one_line_only(self):
        for breakage, expected in ((MISSING, None), (ZERO, 0.0), (X1000, 3_794_000.0)):
            broken = break_line(self.whole, "net_income", breakage)
            self.assertEqual(broken.annual[2025].get("net_income"), expected)
            self.assertEqual(broken.annual[2024], self.whole.annual[2024])
            self.assertEqual({k: v for k, v in broken.annual[2025].items() if k != "net_income"},
                             {k: v for k, v in self.whole.annual[2025].items() if k != "net_income"})
        self.assertEqual(self.whole.annual[2025]["net_income"], 3794.0)

    def test_the_share_count_is_broken_in_every_place_it_is_read_from(self):
        broken = break_line(self.whole, SHARE_COUNT, MISSING)
        self.assertNotIn("diluted_weighted_shares", broken.annual[2025])
        self.assertNotIn("weighted_diluted_shares", broken.balance[2025])
        self.assertNotIn("period_end_shares_outstanding", broken.balance[2025])

    def test_a_line_the_filing_does_not_have_is_not_broken(self):
        del self.whole.annual[2025]["net_income"]
        self.assertIsNone(break_line(self.whole, "net_income", ZERO))


    def test_the_row_names_say_that_a_debt_row_is_missing_and_of_no_other_line(self):
        debt = break_line(self.whole, "long_term_debt", NAMES_MISSING)
        self.assertEqual(debt.unreadable_debt(2025), ["long_term_debt"])
        cash = break_line(self.whole, "cash_and_equivalents", NAMES_MISSING)
        self.assertNotIn("status", cash.field_provenance["FY2025.cash_and_equivalents"])


class TestGrade(unittest.TestCase):
    def setUp(self):
        self.base = make_aapl_audit()
        self.year = self.base.balance_sheet.fiscal_year

    def _grade(self, line, breakage, audit):
        return grade(line, breakage, self.year, _report(self.base), _report(audit))[0]

    def _with(self, line, value):
        audit = copy.deepcopy(self.base)
        setattr(audit.multi_year_history[-1], line, value)
        return audit

    def test_a_missing_line_must_be_named(self):
        self.assertEqual(self._grade("net_income", MISSING, self._with("net_income", None)), "missed")
        named = _named(self._with("net_income", None), "net_income")
        self.assertEqual(self._grade("net_income", MISSING, named), "named")

    def test_a_missing_line_that_still_shows_its_right_value_is_recovered(self):
        self.assertEqual(self._grade("net_income", MISSING, copy.deepcopy(self.base)), "recovered")

    def test_a_missing_line_shown_as_another_number_is_a_miss(self):
        audit = _named(self._with("net_income", 0.0), "net_income")
        self.assertEqual(self._grade("net_income", MISSING, audit), "missed")

    def test_a_wrong_value_used_without_a_word_is_a_miss(self):
        self.assertEqual(self._grade("net_income", X1000, self._with("net_income", 1e8)), "missed")
        self.assertEqual(self._grade("net_income", X1000, self._with("net_income", None)), "not_used")

    def test_another_line_that_changes_is_never_a_pass(self):
        audit = _named(self._with("net_income", None), "net_income")
        audit.multi_year_history[-1].operating_income += 1
        self.assertEqual(self._grade("net_income", MISSING, audit), "changed")

    def test_another_line_or_year_that_is_lost_is_never_a_pass(self):
        audit = _named(self._with("net_income", None), "net_income")
        audit.multi_year_history[-1].operating_income = None
        self.assertEqual(self._grade("net_income", MISSING, audit), "changed")
        audit = _named(self._with("net_income", None), "net_income")
        del audit.multi_year_history[0]
        self.assertEqual(self._grade("net_income", MISSING, audit), "changed")

    def test_naming_another_line_or_mentioning_this_one_is_not_naming_it(self):
        self.assertEqual(self._grade("net_income", MISSING, _named(self._with("net_income", None), "operating_income")), "missed")
        audit = self._with("net_income", None)
        audit.data_quality.warnings.append("operating cash flow is compared with net income")
        self.assertEqual(self._grade("net_income", MISSING, audit), "missed")

    def test_securities_shown_as_not_counted_are_named(self):
        self.base.balance_sheet.marketable_securities = 5.0
        audit = self._with("net_income", self.base.multi_year_history[-1].net_income)
        audit.balance_sheet.marketable_securities = None
        self.assertEqual(self._grade("marketable_securities", MISSING, audit), "missed")
        audit.balance_sheet.uncounted_securities = [UncountedSecurities(label="marketable securities")]
        self.assertEqual(self._grade("marketable_securities", MISSING, audit), "named")

    def test_the_zero_securities_placeholder_may_go_with_the_cash_figure(self):
        self.base.balance_sheet.marketable_securities = 0.0
        audit = _named(copy.deepcopy(self.base), "balance_sheet.cash_and_equivalents")
        audit.balance_sheet.cash_and_equivalents = audit.balance_sheet.marketable_securities = None
        self.assertEqual(self._grade("cash_and_equivalents", MISSING, audit), "named")
        self.base.balance_sheet.marketable_securities = 5.0
        self.assertEqual(self._grade("cash_and_equivalents", MISSING, audit), "changed")

    def test_a_crash_is_a_crash_except_the_reason_that_revenue_is_needed(self):
        crashed = Report(crashed={"financial_audit": "ValueError: tagged: no revenue for both FY2024 and FY2025"})
        self.assertEqual(grade("revenue", MISSING, self.year, _report(self.base), crashed)[0], "refused")
        self.assertEqual(grade("net_income", MISSING, self.year, _report(self.base), crashed)[0], "crashed")

    def test_unknown_is_no_changed_figure(self):
        self.assertEqual(changed_figures({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 1.0, "b": 5.0}), ["b"])


class TestCompanies(unittest.TestCase):
    def test_the_holdout_is_never_read(self):
        sealed = next(iter(broken_field.HOLDOUT))
        with patch.object(broken_field, "ingested_10ks", return_value=[("AAA", 2025), (sealed, 2025), ("AAA", 2024)]):
            self.assertEqual(broken_field.companies(), {"AAA": [2025, 2024]})
            self.assertEqual(broken_field.companies(sealed), {})

    def test_a_company_that_cannot_be_checked_is_listed(self):
        with patch.object(broken_field, "check_company", side_effect=RuntimeError("no tables")):
            self.assertIn("CHECK FAILED: RuntimeError: no tables", broken_field._check(("AAA", [2025]))[3])


if __name__ == "__main__":
    unittest.main()
