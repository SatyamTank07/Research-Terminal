"""llm_fallback: every figure the model copied is confirmed in the printed statements, or its line is a named gap."""

import copy
import unittest

from app.agents.specialized.financial_auditor.context import build_statement_grids, extract_audit_inputs
from app.agents.specialized.financial_auditor.context.transcribe import check_copied_statements
from tests.statement_fixtures import tsla_payloads

YEARS = [2024, 2025]


def _table(rows, caption="(in thousands, except per share data)", chunk_id="t"):
    head = f"{caption}\n\n|  | 2025 | 2024 |\n| :--- | :--- | :--- |\n"
    return [{"chunk_id": chunk_id, "fiscal_year": 2025, "table_markdown": head + "\n".join(f"| {r} |" for r in rows)}]


def _filing(caption="(in thousands, except per share data)", balance_rows=None):
    return {
        "income_statement": _table([
            "Homes sold | $17,000,000 | $16,000,000", "Costs | 13,000,000 | 12,000,000",
            "Income before income taxes | 3,900,000 | 3,800,000", "Net loss of affiliates | (250,000) | (100,000)",
            "Net income | $3,000,000 | $2,900,000", "Weighted-average diluted shares | 205,000 | 212,000"], caption, "is"),
        "balance_sheet": _table(balance_rows or [
            "Cash | $1,600,000 | $1,800,000", "Notes due within a year | 20,000 | 30,000", "Commercial paper | 5,000 | —",
            "Total assets | $17,400,000 | $16,100,000", "Shareholders' equity | 12,100,000 | 10,400,000",
            "Total liabilities and equity | $17,400,000 | $16,100,000"], caption, "bs"),
        "cash_flow": _table([
            "Cash from operations | 1,700,000 | 2,200,000", "Capital expenditures | (118,000) | (93,000)"], caption, "cf"),
    }


def _reply(**changes):
    """The reply as the model writes it: figures as printed. `changes` replaces fields of FY2025."""
    annual = {
        2025: {"revenue": 17000000, "net_income": 3000000, "operating_cash_flow": 1700000, "capital_expenditures": 118000,
               "diluted_weighted_shares": 205000, "total_assets": 17400000},
        2024: {"revenue": 16000000, "net_income": 2900000, "operating_cash_flow": 2200000, "capital_expenditures": 93000,
               "diluted_weighted_shares": 212000, "total_assets": 16100000},
    }
    balance = {"cash_and_equivalents": 1600000, "short_term_debt": [20000, 5000], "stockholders_equity": 12100000,
               "total_assets": 17400000, "weighted_diluted_shares": 205000}
    for field, value in changes.items():
        for record in (annual[2025], balance):
            if field in record or record is annual[2025]:
                record[field] = value
    return {"annual_financials": [{"fiscal_year": y, **v} for y, v in annual.items()],
            "balance_sheet": {"fiscal_year": 2025, **balance}}


def _check(reply, tables=None, parsed=None, **kwargs):
    log = []
    return check_copied_statements(reply, tables or _filing(), parsed, 2025, YEARS, log, **kwargs), log


class TestCheckCopiedStatements(unittest.TestCase):
    def test_every_caption_of_thousands_gives_millions(self):
        for caption in ("(in thousands, except per share data)", "($000's omitted, except per share data)", "(000s omitted)"):
            with self.subTest(caption=caption):
                kept, _ = _check(_reply(), _filing(caption))
                self.assertEqual(kept.years, YEARS)
                self.assertEqual(kept.annual[2025]["revenue"], 17000.0)
                self.assertEqual(kept.annual[2025]["capital_expenditures"], 118.0)
                self.assertEqual(kept.balance[2025]["weighted_diluted_shares"], 205.0)
                self.assertEqual(kept.balance[2025]["short_term_debt"], 25.0)  # the two printed lines, added by code

    def test_a_table_without_a_unit_has_the_one_its_filing_states(self):
        tables = _filing()
        tables["balance_sheet"][0]["table_markdown"] = tables["balance_sheet"][0]["table_markdown"].split("\n\n", 1)[1]
        kept, _ = _check(_reply(), tables)
        self.assertEqual(kept.balance[2025]["cash_and_equivalents"], 1600.0)

    def test_a_figure_that_is_not_printed_for_the_year_costs_only_its_line(self):
        for value, reason in ((3123456, "not printed for FY2025"), (2900000, "not printed for FY2025"), (0, "the model wrote 0")):
            with self.subTest(value=value):
                kept, log = _check(_reply(net_income=value))
                self.assertNotIn("net_income", kept.annual[2025])
                self.assertEqual(kept.annual[2025]["revenue"], 17000.0)
                self.assertIn("FY2025.net_income", kept.missing_fields)
                self.assertIn(reason, " ".join(log))
                self.assertIn(reason, kept.field_provenance["FY2025.net_income"]["status"])

    def test_a_figure_of_another_statement_is_not_used(self):
        kept, _ = _check(_reply(operating_cash_flow=3000000))
        self.assertNotIn("operating_cash_flow", kept.annual[2025])

    def test_a_loss_copied_as_a_profit_is_not_used(self):
        kept, log = _check(_reply(net_income=250000))
        self.assertNotIn("net_income", kept.annual[2025])
        self.assertIn("printed with the other sign", " ".join(log))

    def test_profit_before_tax_is_not_operating_income(self):
        kept, log = _check(_reply(operating_income=3900000))
        self.assertNotIn("operating_income", kept.annual[2025])
        self.assertIn('is printed as "Income before income taxes"', " ".join(log))

    def test_a_side_table_is_not_the_balance_sheet_and_its_debt_is_unknown(self):
        kept, _ = _check(_reply(), _filing(balance_rows=["Cash | $1,600,000 | $1,800,000", "Total assets | $17,400,000 | $16,100,000"]))
        self.assertEqual(kept.balance.get(2025, {}).keys() - {"weighted_diluted_shares"}, set())
        self.assertEqual(kept.to_balance_sheet_input(), {
            "fiscal_year": 2025, "weighted_diluted_shares": 205.0, "short_term_debt": None, "long_term_debt": None})
        self.assertEqual(kept.annual[2025]["revenue"], 17000.0)

    def test_a_debt_line_that_fails_is_unknown_and_an_omitted_one_is_none_reported(self):
        record = _check(_reply(short_term_debt=0))[0].to_balance_sheet_input()
        self.assertIsNone(record["short_term_debt"])
        self.assertNotIn("long_term_debt", record)

    def test_without_two_years_of_printed_revenue_there_is_no_audit(self):
        self.assertIsNone(_check(_reply(revenue=99))[0])
        for reply in ({}, {"annual_financials": "n/a"}, {"annual_financials": [None, {"fiscal_year": "x"}]}):
            self.assertIsNone(_check(reply)[0])


class TestBesideParsedStatements(unittest.TestCase):
    def setUp(self):
        self.parsed = extract_audit_inputs(build_statement_grids(tsla_payloads()), 2025, [2023, 2024, 2025])

    def _reply(self, **balance):
        return {"annual_financials": [{"fiscal_year": 2025, "revenue": 94827, "net_income": 3794}],
                "balance_sheet": {"fiscal_year": 2025, "total_assets": 137806, **balance}}

    def test_the_parsed_value_is_kept_over_a_different_copy(self):
        before = copy.deepcopy(self.parsed.balance)
        kept, log = _check(self._reply(cash_and_equivalents=27546), tsla_payloads(), self.parsed)
        self.assertEqual(kept.balance[2025]["cash_and_equivalents"], 16513.0)
        self.assertIn("Disagreement on FY2025.cash_and_equivalents: parsed 16,513.00 kept", " ".join(log))
        self.assertEqual(self.parsed.balance, before)

    def test_the_copy_fills_a_line_the_parser_did_not_find(self):
        del self.parsed.balance[2025]["cash_and_equivalents"]
        kept, _ = _check(self._reply(cash_and_equivalents=16513), tsla_payloads(), self.parsed)
        self.assertEqual(kept.balance[2025]["cash_and_equivalents"], 16513.0)
        self.assertEqual(kept.field_provenance["FY2025.cash_and_equivalents"]["chunk_id"], "tsla-bs")

    def test_a_parsed_balance_sheet_that_does_not_balance_gives_way_to_the_copy(self):
        self.parsed.balance[2025]["cash_and_equivalents"] = 1.0
        kept, log = _check(self._reply(cash_and_equivalents=16513), tsla_payloads(), self.parsed, parsed_balance_failed=True)
        self.assertEqual(kept.balance[2025]["cash_and_equivalents"], 16513.0)
        self.assertIn("does not balance", " ".join(log))


if __name__ == "__main__":
    unittest.main()
