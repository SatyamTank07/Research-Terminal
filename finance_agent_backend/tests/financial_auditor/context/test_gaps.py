"""A tagged extraction kept with its unread lines as named gaps."""

import unittest

from app.agents.specialized.financial_auditor.context.extract import ExtractionResult
from app.agents.specialized.financial_auditor.context.gaps import drop_invalid_values, inputs_are_valid, keep_with_gaps
from app.agents.specialized.financial_auditor.context.tagged.adapter import finish

YEARS = [2028, 2029, 2030, 2031]


def _extraction(gaps=(), balance_gaps=()):
    """FY2028-2031, complete but for `gaps` ((year, line), ...) and the target year's `balance_gaps`."""
    result = ExtractionResult(fiscal_year=2031, extractor="tagged", identity_checks=[])
    for year in YEARS:
        result.annual[year] = {"revenue": 100.0, "operating_income": 15.0, "net_income": 10.0, "operating_cash_flow": 20.0,
                               "capital_expenditures": 5.0, "diluted_weighted_shares": 50.0}
        result.balance[year] = {"cash_and_equivalents": 30.0, "stockholders_equity": 80.0, "short_term_debt": 1.0,
                                "long_term_debt": 9.0, "weighted_diluted_shares": 50.0}
    for year, name in [*gaps, *((2031, name) for name in balance_gaps)]:
        for values in (result.annual, result.balance):
            values[year].pop(name, None)
        result.field_provenance[f"FY{year}.{name}"] = {"status": "gap: ambiguous", "filing_year": 2031}
    return finish(result, YEARS, [])


class WindowTests(unittest.TestCase):
    def test_the_target_year_and_the_year_before_are_kept_and_the_gap_is_named_once(self):
        kept = keep_with_gaps(_extraction([(2031, "net_income")]), YEARS)
        self.assertEqual((kept.years, kept.has_gaps), (YEARS, True))
        self.assertEqual(kept.missing_fields.count("FY2031.net_income"), 1)
        self.assertIn("FY2031: net income could not be read or confirmed (ambiguous); what needs it is unknown, not "
                      "counted as $0.", kept.warnings)

    def test_an_older_year_that_misses_a_line_the_target_year_has_is_left_out(self):
        kept = keep_with_gaps(_extraction([(2031, "net_income"), (2029, "operating_income")]), YEARS)
        self.assertEqual(kept.years, [2030, 2031])
        self.assertIn("FY2029 excluded from the audit window (missing: operating_income).", kept.warnings)

    def test_an_older_year_missing_what_the_target_year_misses_too_stays(self):
        kept = keep_with_gaps(_extraction([(y, "operating_income") for y in YEARS]), YEARS)
        self.assertEqual(kept.years, YEARS)

    def test_a_gap_in_the_year_before_is_named_and_not_called_excluded(self):
        kept = keep_with_gaps(_extraction([(2030, "capital_expenditures")]), YEARS)
        self.assertEqual(kept.years, YEARS)
        self.assertIn("FY2030.capital_expenditures", kept.missing_fields)
        self.assertNotIn("excluded", " ".join(kept.warnings))

    def test_without_revenue_for_two_years_there_is_no_audit(self):
        self.assertIsNone(keep_with_gaps(_extraction([(2031, "revenue")]), YEARS))
        self.assertIsNone(keep_with_gaps(_extraction([(2030, "revenue")]), YEARS))

    def test_the_balance_sheet_and_share_count_gaps_are_named(self):
        kept = keep_with_gaps(_extraction([(2031, "diluted_weighted_shares")], ("cash_and_equivalents", "weighted_diluted_shares")),
                              YEARS)
        self.assertIn("FY2031.balance_sheet.cash_and_equivalents", kept.missing_fields)
        self.assertIn("FY2031.share_count (weighted diluted or period-end)", kept.missing_fields)
        self.assertTrue(inputs_are_valid(kept))

    def test_the_extraction_itself_is_not_changed(self):
        extraction = _extraction([(2031, "net_income")])
        before = (list(extraction.years), list(extraction.missing_fields), list(extraction.warnings))
        keep_with_gaps(extraction, YEARS)
        self.assertEqual((extraction.years, extraction.missing_fields, extraction.warnings, extraction.has_gaps), (*before, False))


class InvalidValueTests(unittest.TestCase):
    def test_a_valid_extraction_is_left_alone(self):
        extraction = _extraction()
        drop_invalid_values(extraction)
        self.assertEqual((extraction.years, extraction.warnings), (YEARS, []))

    def test_a_refused_value_is_a_gap_with_its_reason(self):
        extraction = _extraction()
        extraction.annual[2031]["capital_expenditures"] = -5.0
        self.assertFalse(inputs_are_valid(extraction))
        drop_invalid_values(extraction)
        self.assertNotIn("capital_expenditures", extraction.annual[2031])
        self.assertEqual(extraction.years, [])
        self.assertIn("FY2031: capital expenditures of -5.00 was not used", extraction.warnings[0])
        self.assertTrue(inputs_are_valid(keep_with_gaps(extraction, YEARS)))

    def test_a_refused_value_in_an_old_year_only_shortens_the_window(self):
        extraction = _extraction()
        extraction.annual[2028]["capital_expenditures"] = -5.0
        drop_invalid_values(extraction)
        self.assertEqual(extraction.years, [2029, 2030, 2031])

    def test_a_refused_debt_value_is_unknown_debt_not_zero(self):
        extraction = _extraction()
        extraction.balance[2031]["short_term_debt"] = -1.0
        drop_invalid_values(extraction)
        self.assertEqual(extraction.unreadable_debt(2031), ["short_term_debt"])
        self.assertIsNone(extraction.to_balance_sheet_input()["short_term_debt"])

    def test_a_share_count_of_zero_leaves_both_places_it_is_kept(self):
        extraction = _extraction()
        extraction.annual[2031]["diluted_weighted_shares"] = extraction.balance[2031]["weighted_diluted_shares"] = 0.0
        drop_invalid_values(extraction)
        self.assertNotIn("diluted_weighted_shares", extraction.annual[2031])
        self.assertNotIn("weighted_diluted_shares", extraction.balance[2031])


if __name__ == "__main__":
    unittest.main()
