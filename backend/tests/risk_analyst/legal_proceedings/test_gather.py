"""Legal proceedings: Item 3 when it has substance, else the statement note it points to, scored by litigation terms."""

import unittest
from unittest.mock import patch

from app.agents.specialized.risk_analyst.modules.legal_proceedings import (
    gather_legal_proceedings,
    is_legal_note_chunk,
    litigation_score,
)
from tests.risk_analyst.item1a_fixtures import item1a_chunk

GATHER = "app.agents.specialized.risk_analyst.modules.legal_proceedings.gather"
CROSS_REFERENCE = (
    "For a description of our material pending legal proceedings, see Note 13, Commitments and Contingencies, to the "
    "consolidated financial statements included elsewhere in this Annual Report on Form 10-K."
)
LAWSUIT = (
    "A purported stockholder filed a class action lawsuit in the Court of Chancery alleging breach of fiduciary duty. "
    "The plaintiffs seek damages and an injunction. The court granted the motion and the defendants appealed. "
    "Another complaint alleges antitrust violations; the proceedings are ongoing and no settlement has been reached. "
)
ACCRUAL_POLICY = (
    "We accrue for loss contingencies, including litigation, when a loss is probable and estimable. " + "Revenue " * 60
)


def _note(chunk_id: str, content: str, idx: int):
    return item1a_chunk(chunk_id, content, idx, item="Item 8")


class TestLitigationScore(unittest.TestCase):
    def test_counts_litigation_terms(self):
        self.assertEqual(litigation_score("The lawsuit and the class action were settled in court."), 4)
        self.assertEqual(litigation_score(""), 0)

    def test_a_note_chunk_needs_many_terms_densely(self):
        self.assertTrue(is_legal_note_chunk(_note("n1", LAWSUIT, 0)))
        self.assertFalse(is_legal_note_chunk(_note("p1", ACCRUAL_POLICY, 0)))
        self.assertFalse(is_legal_note_chunk(_note("d1", LAWSUIT + "Revenue grew in every segment. " * 200, 0)))


class TestGatherLegalProceedings(unittest.TestCase):
    def test_substantive_item_3_is_read_as_is(self):
        item3 = [item1a_chunk("i1", LAWSUIT * 3, 0, item="Item 3")]
        legal = gather_legal_proceedings(item3, [_note("n1", LAWSUIT, 9)])
        self.assertEqual(legal.source, "item_3")
        self.assertEqual([c.chunk_id for c in legal.chunks], ["i1"])

    def test_a_cross_reference_follows_the_note(self):
        item3 = [item1a_chunk("i1", CROSS_REFERENCE, 0, item="Item 3")]
        notes = [_note("p1", ACCRUAL_POLICY, 3), _note("n2", LAWSUIT, 8), _note("n1", LAWSUIT, 7)]
        legal = gather_legal_proceedings(item3, notes)
        self.assertEqual(legal.source, "legal_note")
        self.assertEqual([c.chunk_id for c in legal.chunks], ["n1", "n2"])
        self.assertEqual(legal.chars, 2 * len(LAWSUIT))

    def test_the_budget_keeps_the_strongest_chunks_in_filing_order(self):
        notes = [_note("weak", LAWSUIT + "The court ruled. ", 1), _note("strong", LAWSUIT * 2, 2), _note("mid", LAWSUIT, 3)]
        with patch(f"{GATHER}.LEGAL_CHAR_BUDGET", len(LAWSUIT) * 3 + 5):
            legal = gather_legal_proceedings([], notes)
        self.assertEqual([c.chunk_id for c in legal.chunks], ["strong", "mid"])

    def test_a_short_item_3_stands_when_no_note_is_found(self):
        item3 = [item1a_chunk("i1", "We are not currently a party to any material legal proceedings.", 0, item="Item 3")]
        legal = gather_legal_proceedings(item3, [_note("p1", ACCRUAL_POLICY, 3)])
        self.assertEqual((legal.source, [c.chunk_id for c in legal.chunks]), ("item_3", ["i1"]))

    def test_nothing_found(self):
        legal = gather_legal_proceedings([], [])
        self.assertEqual((legal.source, legal.chunks, legal.chars), ("none", [], 0))


if __name__ == "__main__":
    unittest.main()
