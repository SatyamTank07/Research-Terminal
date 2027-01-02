"""Input corrections: a cited override is applied only to a known field of an existing record."""

import unittest

from app.agents.specialized.financial_auditor.context import build_statement_grids, extract_audit_inputs
from app.agents.specialized.financial_auditor.modules.statement_integrity import (
    InputCorrection,
    apply_input_corrections,
    cites_figure,
    screen_cited_corrections,
)
from tests.statement_fixtures import tsla_payloads


def _tsla_inputs():
    return extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025]).to_tool_kwargs()


class TestApplyInputCorrections(unittest.TestCase):
    def test_a_cited_correction_replaces_the_value_and_keeps_the_original_untouched(self):
        inputs = _tsla_inputs()
        inputs["balance_sheet"]["marketable_securities"] = 0.0
        out = apply_input_corrections(inputs, [
            InputCorrection(target="balance_sheet", fiscal_year=2025, field="marketable_securities",
                            value=27546.0, reason="Short-term investments row", source_chunk_id="bs"),
        ])
        self.assertEqual(out["inputs"]["balance_sheet"]["marketable_securities"], 27546.0)
        self.assertEqual(inputs["balance_sheet"]["marketable_securities"], 0.0)
        self.assertEqual(out["applied"][0]["previous_value"], 0.0)

    def test_a_missing_line_is_never_filled(self):
        inputs = _tsla_inputs()
        del inputs["annual_financials"][-1]["operating_income"]
        inputs["balance_sheet"]["short_term_debt"] = None  # unreadable, not "none reported"
        out = apply_input_corrections(inputs, [
            InputCorrection(target="annual", fiscal_year=2025, field="operating_income", value=5277.0, reason="x"),
            InputCorrection(target="balance_sheet", fiscal_year=2025, field="short_term_debt", value=1.0, reason="x"),
        ])
        self.assertEqual((out["applied"], out["inputs"]), ([], inputs))
        self.assertEqual({r["rejection"] for r in out["rejected"]},
                         {"the line is missing from the inputs; a correction cannot fill it"})

    def test_debt_that_was_omitted_as_none_reported_can_be_corrected(self):
        inputs = _tsla_inputs()
        inputs["balance_sheet"].pop("short_term_debt", None)
        out = apply_input_corrections(inputs, [
            InputCorrection(target="balance_sheet", fiscal_year=2025, field="short_term_debt", value=1.0, reason="x"),
        ])
        self.assertEqual(out["inputs"]["balance_sheet"]["short_term_debt"], 1.0)

    def test_an_unknown_field_is_rejected(self):
        out = apply_input_corrections(_tsla_inputs(), [
            InputCorrection(target="balance_sheet", fiscal_year=2025, field="not_a_field", value=1.0, reason="x"),
        ])
        self.assertEqual(out["rejected"][0]["rejection"], "unknown field 'not_a_field'")

    def test_the_fiscal_year_itself_cannot_be_corrected(self):
        out = apply_input_corrections(_tsla_inputs(), [
            InputCorrection(target="annual", fiscal_year=2025, field="fiscal_year", value=2024.0, reason="x"),
        ])
        self.assertEqual(len(out["rejected"]), 1)

    def test_a_year_outside_the_window_is_rejected(self):
        out = apply_input_corrections(_tsla_inputs(), [
            InputCorrection(target="annual", fiscal_year=2019, field="revenue", value=1.0, reason="x"),
        ])
        self.assertEqual(out["rejected"][0]["rejection"], "no annual record for FY2019")

    def test_a_prior_balance_sheet_correction_must_name_its_year(self):
        out = apply_input_corrections(_tsla_inputs(), [
            InputCorrection(target="prior_balance_sheet", fiscal_year=2025, field="long_term_debt", value=1.0, reason="x"),
        ])
        self.assertEqual(out["rejected"][0]["rejection"], "no prior_balance_sheet record for FY2025")

    def test_a_total_with_the_minority_share_does_not_replace_the_owners_share(self):
        inputs = _tsla_inputs()
        owners = inputs["balance_sheet"]["stockholders_equity"]

        def corrected(value, table):
            return apply_input_corrections(inputs, [
                InputCorrection(target="balance_sheet", fiscal_year=2025, field="stockholders_equity", value=value,
                                reason="Total equity row", source_chunk_id="bs"),
            ], {"bs": table})

        for table in ("| Non-controlling interests | 7 | 10 |", "| Noncontrolling interest in subsidiaries | 7,000 | 10,000 |"):
            self.assertIn("minority share", corrected(owners + 7, table)["rejected"][0]["rejection"], table)
        table = "| Non-controlling interests | 7 | 10 |"
        self.assertEqual(len(corrected(owners + 500, table)["applied"]), 1)  # another gap is another mistake
        self.assertEqual(len(corrected(owners - 7, table)["applied"]), 1)  # from the total to the owners' share


TABLE_IN_MILLIONS = "| Short-term investments | 27,546 | 20,424 |\n| Total current liabilities | $ | 31,714 |"
TABLE_IN_THOUSANDS = "| (in thousands) |\n| Restructuring charges | (1,993,456) | 850,000 |"


class TestCitesFigure(unittest.TestCase):
    def test_a_value_printed_in_a_table_in_millions(self):
        self.assertTrue(cites_figure(27546.0, TABLE_IN_MILLIONS))

    def test_a_table_in_thousands_prints_the_value_times_1000_and_may_be_rounded(self):
        self.assertTrue(cites_figure(1993.5, TABLE_IN_THOUSANDS))
        self.assertTrue(cites_figure(850.0, TABLE_IN_THOUSANDS))

    def test_a_negative_value_matches_a_figure_in_parentheses(self):
        self.assertTrue(cites_figure(-1993.456, TABLE_IN_THOUSANDS))

    def test_a_value_the_table_does_not_print_fails(self):
        self.assertFalse(cites_figure(27000.0, TABLE_IN_MILLIONS))

    def test_zero_passes_because_tables_print_it_as_a_dash(self):
        self.assertTrue(cites_figure(0.0, TABLE_IN_MILLIONS))


class TestScreenCitedCorrections(unittest.TestCase):
    POOL = {"bs": TABLE_IN_MILLIONS}

    def _correction(self, value, chunk):
        return InputCorrection(target="balance_sheet", fiscal_year=2025, field="current_liabilities",
                               value=value, reason="Balance sheet row", source_chunk_id=chunk)

    def test_a_value_printed_in_the_cited_table_is_accepted(self):
        accepted, rejected = screen_cited_corrections([self._correction(31714.0, "bs")], self.POOL)
        self.assertEqual((len(accepted), rejected), (1, []))

    def test_a_correction_without_a_cite_is_rejected(self):
        _, rejected = screen_cited_corrections([self._correction(31714.0, None)], self.POOL)
        self.assertEqual(rejected[0]["rejection"], "no source table cited")

    def test_a_cite_to_a_table_the_judge_was_not_shown_is_rejected(self):
        _, rejected = screen_cited_corrections([self._correction(31714.0, "other")], self.POOL)
        self.assertIn("not among the tables shown", rejected[0]["rejection"])

    def test_a_value_the_cited_table_does_not_print_is_rejected(self):
        _, rejected = screen_cited_corrections([self._correction(30000.0, "bs")], self.POOL)
        self.assertEqual(rejected[0]["rejection"], "30,000.00 is not printed in the cited table bs")

if __name__ == "__main__":
    unittest.main()
