"""Where a FAIL breaks in the stored filing: IN TABLE / IN TEXT ONLY / NOT STORED (evals/extraction/diagnose.py)."""

import unittest

from evals.extraction.diagnose import StoredChunk, Where, diagnose, locate, summary
from evals.extraction.field import SecAnswer, SecFact

# AMZN FY2025 debt note: the current part is printed as a subtracted row.
AMZN_DEBT_NOTE = StoredChunk("debt-note", 184, "Item 8", "table", """
| | December 31, | |
| | 2024 | 2025 |
| --- | --- | --- |
| Total face value of long-term debt | 58,000 | 68,836 |
| Less: current portion of long-term debt | ( 5,017 ) | ( 2,748 ) |
| Long-term debt | $ 52,623 | $ 65,648 |
""")
AMZN_DEBT_TEXT = StoredChunk("debt-text", 186, "Item 8", "narrative", (
    "We also utilize other short-term credit facilities for working capital purposes. There were $ 151 million "
    "and $ 455 million of borrowings outstanding under these facilities as of December 31, 2024 and 2025, which "
    "were included in “Accrued expenses and other” on our consolidated balance sheets."
))
# TSLA FY2025: the debt note's current-part total equals interest income by coincidence.
TSLA_INCOME = StoredChunk("income", 171, "Item 8", "table", """
| | 2025 | 2024 |
| --- | --- | --- |
| Interest income | 1,569 | 1,569 |
""")
TSLA_DEBT_NOTE = StoredChunk("tsla-debt", 205, "Item 8", "table", """
| | Current | Long-Term |
| --- | --- | --- |
| Total debt | 1,569 | 6,584 |
""")


def _fact(tag: str, value: float) -> SecFact:
    return SecFact(tag=tag, value=value, accession="0000000000-26-000001", filed="2026-02-01")


AMZN_DEBT = SecAnswer(
    value=68_851.0,
    terms=((1, _fact("ShortTermBorrowings", 455.0)), (1, _fact("LongTermDebtCurrent", 2_748.0)),
           (1, _fact("LongTermDebtNoncurrent", 65_648.0))),
)


class LocateTests(unittest.TestCase):
    def test_a_table_row_is_in_table_even_when_printed_as_a_subtraction(self):
        location = locate("LongTermDebtCurrent", 2_748.0, [AMZN_DEBT_NOTE])

        self.assertEqual(location.where, Where.IN_TABLE)
        self.assertEqual(location.best.label, "Less: current portion of long-term debt")
        self.assertEqual(location.best.chunk.chunk_id, "debt-note")

    def test_a_figure_only_in_a_sentence_is_in_text_only(self):
        location = locate("ShortTermBorrowings", 455.0, [AMZN_DEBT_NOTE, AMZN_DEBT_TEXT])

        self.assertEqual(location.where, Where.IN_TEXT_ONLY)
        self.assertIn("$ 455 million of borrowings", location.best.label)

    def test_a_figure_printed_nowhere_is_not_stored(self):
        location = locate("total_debt", 68_851.0, [AMZN_DEBT_NOTE, AMZN_DEBT_TEXT])

        self.assertEqual((location.where, location.best), (Where.NOT_STORED, None))

    def test_the_figure_must_round_to_the_sec_value(self):
        # 68,836 face value is 15 off the 68,851 answer: a different number, not rounding.
        self.assertEqual(locate("total_debt", 68_851.0, [AMZN_DEBT_NOTE]).where, Where.NOT_STORED)
        self.assertEqual(locate("total_debt", 68_836.4, [AMZN_DEBT_NOTE]).where, Where.IN_TABLE)

    def test_a_table_in_thousands_still_matches(self):
        chunk = StoredChunk("k", 1, "Item 8", "table", "| | 2025 |\n| --- | --- |\n| Short-term borrowings | 455,012 |\n")

        self.assertEqual(locate("ShortTermBorrowings", 455.012, [chunk]).where, Where.IN_TABLE)

    def test_a_rounded_billion_in_text_does_not_match(self):
        chunk = StoredChunk("t", 1, "Item 7", "narrative", "We recorded $2.7 billion of severance costs.")

        self.assertEqual(locate("LongTermDebtCurrent", 2_748.0, [chunk]).where, Where.NOT_STORED)
        self.assertEqual(locate("LongTermDebtCurrent", 2_700.0, [chunk]).where, Where.IN_TEXT_ONLY)

    def test_the_label_sharing_the_tag_words_wins_over_a_coincidence(self):
        location = locate("DebtCurrent", 1_569.0, [TSLA_INCOME, TSLA_DEBT_NOTE])

        self.assertEqual(location.best.label, "Total debt")
        self.assertEqual(location.other_hits, 1)  # the interest income row

    def test_a_table_row_wins_over_text_even_with_a_better_label(self):
        text = StoredChunk("t", 0, "Item 7", "narrative", "Long-term debt current portion was $ 2,748 million.")

        self.assertEqual(locate("LongTermDebtCurrent", 2_748.0, [text, AMZN_DEBT_NOTE]).where, Where.IN_TABLE)

    def test_a_sentence_naming_the_item_wins_over_an_unrelated_table_row(self):
        # AMZN FY2024: 151 of short-term borrowings, and 151 of foreign government securities in Item 7A.
        securities = StoredChunk("7a", 119, "Item 7A", "table",
                                 "| | 2024 |\n| --- | --- |\n| Foreign government and agency securities | 151 |\n")
        text = StoredChunk("t", 180, "Item 8", "narrative", "There were $ 151 million of borrowings outstanding.")

        location = locate("ShortTermBorrowings", 151.0, [securities, text])

        self.assertEqual((location.where, location.other_hits), (Where.IN_TEXT_ONLY, 1))

    def test_an_unrelated_table_row_is_still_reported_when_nothing_else_matches(self):
        securities = StoredChunk("7a", 119, "Item 7A", "table", "| | 2024 |\n| --- | --- |\n| Foreign securities | 151 |\n")

        self.assertEqual(locate("ShortTermBorrowings", 151.0, [securities]).where, Where.IN_TABLE)


class DiagnoseTests(unittest.TestCase):
    def test_a_sum_not_printed_whole_is_searched_part_by_part(self):
        locations = diagnose("total_debt", AMZN_DEBT, [AMZN_DEBT_NOTE, AMZN_DEBT_TEXT])

        self.assertEqual(
            [(loc.name, loc.where) for loc in locations],
            [("ShortTermBorrowings", Where.IN_TEXT_ONLY), ("LongTermDebtCurrent", Where.IN_TABLE),
             ("LongTermDebtNoncurrent", Where.IN_TABLE)],
        )
        self.assertEqual(summary(locations), "IN TABLE + IN TEXT ONLY")

    def test_a_sum_printed_as_one_row_stops_there(self):
        chunk = StoredChunk("bs", 1, "Item 8", "table", "| | 2025 |\n| --- | --- |\n| Total debt | 68,851 |\n")

        locations = diagnose("total_debt", AMZN_DEBT, [chunk])

        self.assertEqual([(loc.name, loc.where) for loc in locations], [("total_debt", Where.IN_TABLE)])

    def test_a_single_fact_answer_is_searched_once(self):
        shares = SecAnswer(value=24_304.0, terms=((1, _fact("CommonStockSharesOutstanding", 24_304.0)),))
        equity = StoredChunk("eq", 186, "Item 15", "table", "| | Shares | Amount |\n| --- | --- | --- |\n"
                                                            "| Balances as of Jan 25, 2026 | 24,304 | $ 24 |\n")

        locations = diagnose("period_end_shares_outstanding", shares, [equity])

        self.assertEqual(len(locations), 1)
        self.assertEqual((locations[0].where, locations[0].best.chunk.item), (Where.IN_TABLE, "Item 15"))


if __name__ == "__main__":
    unittest.main()
