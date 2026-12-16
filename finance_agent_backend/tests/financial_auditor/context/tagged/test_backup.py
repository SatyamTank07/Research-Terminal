"""The backup layer: tried only when a field's role finds no tagged candidate, in order (a tagged line carrying the
field's plain label, then derivations, then the printed table), and used only when a maths check holds with it."""

import unittest

from app.agents.specialized.financial_auditor.context.tagged.backup import GENERIC_LABEL_WORDS, backup_candidates
from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from app.agents.specialized.financial_auditor.context.tagged.roles import Source
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

TABLE = """CONSOLIDATED BALANCE SHEETS (in millions)

| | December 31, 2031 | December 31, 2030 |
|---|---|---|
| Cash | 200 | 150 |
| Total assets | {assets} | 800 |
| Total liabilities and equity | 900 | 800 |
"""


def balance_tree(rows, printed_assets=900, income=(("Revenues", 1000.0), ("NetIncomeLoss", 100.0)), calcs=()):
    return make_tree({"income_statement": list(income), "balance_sheet": rows}, calcs,
                     chunk_markdown={"balance_sheet": TABLE.format(assets=printed_assets)})


WITHOUT_ASSETS = [("CashAndCashEquivalentsAtCarryingValue", 200.0), ("LiabilitiesAndStockholdersEquity", 900.0)]


class BackupOrderTests(unittest.TestCase):
    def test_the_backup_never_runs_when_a_tag_candidate_exists(self):
        asked = []

        def spy(tree, role, period):
            asked.append(role.name)
            return []

        tree = balance_tree([("Assets", 900.0), ("LiabilitiesAndStockholdersEquity", 900.0)])
        resolve_filing(tree, [PERIOD_END], spy)
        self.assertNotIn("total_assets", asked)
        self.assertNotIn("revenue", asked)

    def test_a_tagged_line_carrying_the_plain_label_comes_before_the_table(self):
        rows = [("CashAndCashEquivalentsAtCarryingValue", 200.0),
                ("exco:AssetsAll", 900.0, {"row_label": "Total assets"}),
                ("LiabilitiesAndStockholdersEquity", 900.0)]
        tree = balance_tree(rows, printed_assets=950, calcs=[("exco:AssetsAll", "CashAndCashEquivalentsAtCarryingValue", 1.0)])
        (candidate,) = backup_candidates(tree, FIELD_ROLES["total_assets"], PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (900.0, Source.COMPANY_TAG))

    def test_the_table_is_read_when_nothing_is_tagged(self):
        (candidate,) = backup_candidates(balance_tree(WITHOUT_ASSETS), FIELD_ROLES["total_assets"], PERIOD_END)
        self.assertEqual((candidate.value / M, candidate.source), (900.0, Source.TABLE))

    def test_a_field_without_plain_label_words_reads_no_table(self):
        self.assertEqual(backup_candidates(balance_tree(WITHOUT_ASSETS), FIELD_ROLES["accounts_payable"], PERIOD_END), [])


class BackupConfirmationTests(unittest.TestCase):
    def test_a_table_value_a_check_holds_with_is_picked(self):
        result = resolve_filing(balance_tree(WITHOUT_ASSETS), [PERIOD_END], backup_candidates)[("total_assets", PERIOD_END)]
        self.assertEqual((result.status, result.value / M, result.source), (Status.PICKED, 900.0, "table"))
        self.assertIn("balance", result.reason)

    def test_a_table_value_no_check_holds_with_is_a_gap(self):
        tree = balance_tree([("CashAndCashEquivalentsAtCarryingValue", 200.0), ("StockholdersEquity", 900.0)])
        result = resolve_filing(tree, [PERIOD_END], backup_candidates)[("total_assets", PERIOD_END)]
        self.assertIs(result.status, Status.GAP_BACKUP_NOT_CONFIRMED)
        self.assertIsNone(result.value)

    def test_a_backup_value_that_breaks_a_check_is_the_only_one_gapped(self):
        income_table = """CONSOLIDATED STATEMENTS OF EARNINGS (in millions)

| | 2031 | 2030 |
|---|---|---|
| Net revenues | 1,000 | 900 |
| Gross margin | 300 | 250 |
"""
        tree = make_tree({"income_statement": [("Revenues", 1000.0), ("CostOfRevenue", 600.0), ("NetIncomeLoss", 100.0)],
                          "balance_sheet": [("Assets", 900.0), ("LiabilitiesAndStockholdersEquity", 900.0)]},
                         chunk_markdown={"income_statement": income_table})
        results = resolve_filing(tree, [PERIOD_END], backup_candidates)
        self.assertTrue(results[("gross_profit", PERIOD_END)].status.is_gap)
        self.assertIs(results[("revenue", PERIOD_END)].status, Status.PICKED)
        self.assertIs(results[("cost_of_revenue", PERIOD_END)].status, Status.PICKED)


class LabelWordsTests(unittest.TestCase):
    def test_label_words_name_only_known_fields_in_plain_lowercase(self):
        for field, phrases in GENERIC_LABEL_WORDS.items():
            self.assertIn(field, FIELD_ROLES)
            for phrase in phrases:
                self.assertEqual(phrase, phrase.lower().strip())


if __name__ == "__main__":
    unittest.main()
