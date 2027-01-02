"""What is shown under an option: the place, the tag and, for an amount from a note, the rows or the sentence that print
it. All filings here are made up."""

import unittest
from dataclasses import replace

from app.agents.specialized.financial_auditor.context.tagged.confidence import questions_for, shared_text
from app.agents.specialized.financial_auditor.context.tagged.decide import decision_prompt
from app.agents.specialized.financial_auditor.context.tagged.definitions import FIELD_DEFINITIONS, REVIEW_DEFINITIONS
from app.agents.specialized.financial_auditor.context.tagged.evidence import option_lines, related_lines
from app.agents.specialized.financial_auditor.context.tagged.options import FieldOptions, Option
from app.agents.specialized.financial_auditor.context.tagged.roles import Candidate, Source
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, SHARES, make_tree

EQUITY_TABLE = """# STATEMENT OF EQUITY

42

(Shares in millions)

|  | 2031 |  |
| :--- | :--- | :--- |
|  | Shares | $ |
| Beginning balance | 640.0 | 5,000 |
| Net income |  | 900 |
| Dividends |  | ( 300 ) |
| Repurchases | ( 5.0 ) | ( 200 ) |
| Other |  | 1 |
| Total equity | 635.0 | 5,401 |
| Dividends per share | $1.10 |  |"""
SENTENCE = "We run a plan. Before tax, stock-based compensation expense for 2031 was $ 242 million. It vests over time."


def printed(tree, concept, value=None, label="x"):
    fact = next(f for f in tree.facts_by_concept[f"us-gaap:{concept}"] if f.period_end == PERIOD_END)
    return Option("a", fact.value if value is None else value, (label,),
                  Candidate("f", fact.value, fact.decimals, (fact,), Source.TAG))


def with_texts(tree, texts=None, prose=(), **fact_text):
    """The tree with chunk texts, and each concept's facts carrying the text the filing prints."""
    for concept, text in fact_text.items():
        facts = tree.facts_by_concept[f"us-gaap:{concept}"]
        facts[:] = [replace(fact, text=text) for fact in facts]
    return replace(tree, texts=texts or {}, prose=tuple(prose))


class OptionLineTests(unittest.TestCase):
    def equity(self, **row):
        tree = make_tree({"balance_sheet": [("StockholdersEquity", 5401)]}, notes={"Equity": [
            ("CommonStockSharesOutstanding", 635, {**SHARES, "duration": False, "chunk_id": "note",
                                                   "row_label": "Total equity", **row})]})
        return with_texts(tree, {"note": EQUITY_TABLE}, CommonStockSharesOutstanding="635.0")

    def test_an_amount_on_a_shown_statement_has_its_place_and_tag_and_no_rows(self):
        tree = self.equity()
        self.assertEqual(option_lines(tree, printed(tree, "StockholdersEquity")),
                         ["printed in Balance sheet above; tag StockholdersEquity"])

    def test_an_amount_from_a_note_brings_title_heading_and_the_rows_around_it(self):
        tree = self.equity()
        lines = option_lines(tree, printed(tree, "CommonStockSharesOutstanding"))
        self.assertEqual(lines[:2], ["printed in a note; tag CommonStockSharesOutstanding", "rows of that note as printed:"])
        shown = "\n".join(lines)
        self.assertIn('"STATEMENT OF EQUITY / (Shares in millions)"', shown)  # without the page number
        self.assertIn("| | Shares | $ |", shown)
        self.assertIn("| Total equity | 635.0 | 5,401 |", shown)
        self.assertIn("| Dividends per share |", shown)
        self.assertNotIn("| Beginning balance |", shown)  # too far from the row
        self.assertIn("| ... |", shown)
        self.assertNotIn(":---", shown)

    def test_an_amount_no_table_holds_brings_its_sentence(self):
        tree = make_tree({"cash_flow": [("DeferredIncomeTaxExpenseBenefit", 5)]},
                         notes={"Plan": [("AllocatedShareBasedCompensationExpense", 242)]})
        tree = with_texts(tree, prose=["In 2031 we sold 242 stores.", SENTENCE],
                          AllocatedShareBasedCompensationExpense="242")
        lines = option_lines(tree, printed(tree, "AllocatedShareBasedCompensationExpense"))
        self.assertEqual(lines[1], "printed in this sentence:")
        self.assertIn("Before tax, stock-based compensation expense for 2031 was $ 242 million.", lines[2])
        self.assertNotIn("stores", lines[2])

    def test_a_number_that_only_looks_the_same_is_not_quoted(self):
        tree = make_tree({"cash_flow": [("DeferredIncomeTaxExpenseBenefit", 5)]},
                         notes={"Plan": [("AllocatedShareBasedCompensationExpense", 242)]})
        tree = with_texts(tree, prose=["In 2031 we sold 242 stores."], AllocatedShareBasedCompensationExpense="242")
        self.assertEqual(option_lines(tree, printed(tree, "AllocatedShareBasedCompensationExpense")),
                         ["printed in a note; tag AllocatedShareBasedCompensationExpense"])

    def test_an_amount_in_the_heading_rows_brings_the_first_rows(self):
        table = "| Opening | 635.0 |\n| Bought | 1 |\n| Sold | ( 2 ) |\n| Paid | 3 |\n| Other | 4 |\n| Closing | 5 |"
        tree = with_texts(self.equity(), {"note": table}, CommonStockSharesOutstanding="635.0")
        shown = "\n".join(option_lines(tree, printed(tree, "CommonStockSharesOutstanding")))
        self.assertIn("| Opening | 635.0 |", shown)
        self.assertIn("| Bought | 1 |", shown)

    def test_an_amount_whose_text_is_not_found_still_has_its_place(self):
        tree = with_texts(self.equity(), {})
        self.assertEqual(option_lines(tree, printed(tree, "CommonStockSharesOutstanding")),
                         ["printed in a note; tag CommonStockSharesOutstanding"])

    def test_a_pick_that_carries_no_fact_is_found_by_its_amount(self):
        tree = self.equity()
        option = Option("a", 5401 * M, ("Total equity",), Candidate("f", 5401 * M, -6, (), Source.TABLE))
        self.assertEqual(option_lines(tree, option), ["printed in Balance sheet above; tag StockholdersEquity"])

    def test_none_of_these_has_no_lines(self):
        self.assertEqual(option_lines(self.equity(), Option("b", None, ("none of these",), None, is_none=True)), [])


class RelatedTests(unittest.TestCase):
    def tree(self):
        return make_tree({"income_statement": [("InterestExpense", 100), ("IncomeTaxExpenseBenefit", 30)]}, notes={
            "Debt": [("InterestExpenseDebt", 90, {"chunk_id": "note"}), ("InterestCostsCapitalized", 12, {"chunk_id": "note"}),
                     ("InterestExpenseLongTermDebt", {"2030-12-31": 80}, {"chunk_id": "note"}),
                     ("AdvertisingExpense", 70, {"chunk_id": "note"})]})

    def related(self, tree):
        return related_lines(tree, FieldOptions("interest_expense", PERIOD_END,
                                                (printed(tree, "InterestExpense"),), "a"))

    def test_close_amounts_of_the_same_period_only(self):
        found = "\n".join(self.related(self.tree()))
        self.assertIn("InterestExpenseDebt: 90,000,000 (tag InterestExpenseDebt)", found)
        self.assertNotIn("80,000,000", found)  # another year
        self.assertNotIn("Advertising", found)  # only the word "expense" in common
        self.assertNotIn("100,000,000", found)  # already an option

    def test_what_the_longer_wording_leaves_out_is_not_called_close(self):
        tree = make_tree({"balance_sheet": [("ShortTermInvestments", 100)]}, notes={
            "Cash": [("CashAndCashEquivalentsFairValueDisclosure", 900, {"duration": False, "chunk_id": "note"})]})
        options = FieldOptions("marketable_securities", PERIOD_END, (printed(tree, "ShortTermInvestments"),), "a")
        self.assertEqual(related_lines(tree, options), [])

    def test_the_prompt_says_so_when_there_is_none(self):
        tree = make_tree({"income_statement": [("InterestExpense", 100)]})
        options = FieldOptions("interest_expense", PERIOD_END, (printed(tree, "InterestExpense"),), "a")
        self.assertIn("print no other amount with a name close to this definition",
                      decision_prompt(tree, {("interest_expense", PERIOD_END): options}))


class WordingTests(unittest.TestCase):
    def test_the_decision_reads_the_longer_wording_and_the_confidence_step_does_not(self):
        """The confidence cut-off was calibrated on the short definitions, so its questions must not change."""
        tree = make_tree({"income_statement": [("InterestExpense", 100)]}, chunk_markdown={"income_statement": "| x |"})
        key = ("interest_expense", PERIOD_END)
        options = {key: FieldOptions(*key, (printed(tree, "InterestExpense"),), "a")}
        self.assertNotEqual(REVIEW_DEFINITIONS["interest_expense"], FIELD_DEFINITIONS["interest_expense"])
        self.assertIn(REVIEW_DEFINITIONS["interest_expense"], decision_prompt(tree, options))
        (question,) = questions_for(options)
        self.assertIn(FIELD_DEFINITIONS["interest_expense"], question.prompt)
        self.assertIn(FIELD_DEFINITIONS["interest_expense"], shared_text(tree, ["interest_expense"]))

    def test_every_field_has_a_wording(self):
        self.assertEqual(set(REVIEW_DEFINITIONS), set(FIELD_DEFINITIONS))


if __name__ == "__main__":
    unittest.main()
