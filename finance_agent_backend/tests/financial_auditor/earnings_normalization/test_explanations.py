"""What the filing says about a row: the notes its marks point to, or the sentence that gives its amount."""

import re
import unittest
from types import SimpleNamespace

from app.agents.specialized.financial_auditor.modules.earnings_normalization.explanations import (
    MAX_NOTE_CHARS,
    Passage,
    notes_of_row,
    sentences_on,
)

WRITE_DOWN = [re.compile(r"\bimpair|\bwrite ?(?:down|off)")]


def tree(table, *after, prose=()):
    return SimpleNamespace(texts={"table": table, **{f"after-{number}": text for number, text in enumerate(after)}}, prose=tuple(prose))


class TestNotesUnderATable(unittest.TestCase):
    def test_a_mark_in_the_label_points_to_its_note(self):
        filing = tree("| Write-downs (2) | 30 | 20 |\n| Closures (1) | 5 | 4 |",
                      "(1) Two plants closed for $5 million.\n\n(2) In 2031 a brand lost $30 million of its value.")
        self.assertEqual(notes_of_row(filing, "table", "Write-downs (2)"), ("In 2031 a brand lost $30 million of its value.",))
        self.assertEqual(notes_of_row(filing, "table", "Write-downs"), notes_of_row(filing, "table", "Write-downs (2)"))

    def test_marks_without_brackets_stand_in_the_cell_after_the_amount(self):
        filing = tree("| Write-downs | ( 30 ) | 1,2 | ( 20 ) | 1 |", "1 Brand A lost $ 20 million in 2030.\n\n2 Brand B lost $ 10 million.")
        self.assertEqual(notes_of_row(filing, "table", "Write-downs"), ("Brand A lost $20 million in 2030.", "Brand B lost $10 million."))

    def test_a_small_amount_is_not_taken_for_a_mark(self):
        filing = tree("| Write-downs | 30 | 12 |", "1 Brand A lost $20 million in 2030.")
        self.assertEqual(notes_of_row(filing, "table", "Write-downs"), ())

    def test_notes_run_over_pages_and_end_where_other_text_begins(self):
        filing = tree("| Write-downs (1) (2) (3) | 30 |", "(1) One brand, $5 million.\n\n44\n\nTable of Contents", "(2) Another brand, $6 million.",
                      "The company also sold a plant for $9 million in the year and then rented it back from the buyer.\n(3) Not a note of it, $7 million.")
        self.assertEqual(notes_of_row(filing, "table", "Write-downs (1) (2) (3)"), ("One brand, $5 million.", "Another brand, $6 million."))

    def test_text_that_does_not_open_with_the_first_note_is_no_note(self):
        self.assertEqual(notes_of_row(tree("| Write-downs (1) | 30 |", "(4) Something, $5 million."), "table", "Write-downs (1)"), ())

    def test_only_sentences_with_an_amount_or_a_year_are_kept_and_a_long_note_is_cut(self):
        filing = tree("| Write-downs (1) | 30 |", "(1) It was measured with level 3 inputs. A brand lost $30 million.")
        self.assertEqual(notes_of_row(filing, "table", "Write-downs (1)"), ("A brand lost $30 million.",))
        long = notes_of_row(tree("| Write-downs (1) | 30 |", "(1) A brand lost $30 million" + " and more" * 200 + "."), "table", "Write-downs (1)")
        self.assertLessEqual(len(long[0]), MAX_NOTE_CHARS + 4)


class TestSentences(unittest.TestCase):
    PROSE = ("An impairment of $ 30 million was recorded. In 2031 an impairment of $30 million hit the brand, and $4 million the plant. "
             "We paid $30 million of dividends.", "Impairment rose to $130 million.")

    def found(self, *amounts, kinds=WRITE_DOWN):
        return sentences_on([Passage("p", one) for text in self.PROSE for one in re.split(r"(?<=\.) ", text.replace("$ ", "$"))], amounts, kinds)

    def test_the_sentence_with_most_figures_about_this_amount_and_kind(self):
        self.assertEqual(self.found(30.0), ("In 2031 an impairment of $30 million hit the brand, and $4 million the plant.",))

    def test_another_amount_or_kind_is_not_shown(self):
        self.assertEqual(self.found(13.0), ())
        self.assertEqual(self.found(30.4), ())
        self.assertEqual(self.found(30.0, kinds=[]), ())


if __name__ == "__main__":
    unittest.main()
