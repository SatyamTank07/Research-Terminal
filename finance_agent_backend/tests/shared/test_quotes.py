"""Quote and number checks that keep LLM-proposed evidence tied to the filing chunks it cites."""

import unittest

from app.agents.shared.quotes import find_quote_chunk, match_quote, numbers_supported, verify_quote

CONCENTRATION = (
    "We receive a significant amount of our revenue from a limited number of customers. "
    "For fiscal year 2026, sales to one direct customer represented 22% of total revenue and sales to "
    "another direct customer represented 14% of total revenue, all of which were primarily attributable "
    "to the Compute & Networking segment."
)

NEAR = "sales to one customer represented 22% of total revenue and sales to another direct customer represented 14%"
EXACT = "sales to one direct customer represented 22% of total revenue"
UNRELATED = "Our offices are leased under agreements that expire at various dates through the next decade."


def _pool(*chunks):
    return {cid: {"chunk_id": cid, "content": text, "item": "Item 1A", "breadcrumb": None} for cid, text in chunks}


class TestQuoteVerification(unittest.TestCase):
    def test_exact_and_normalized_quotes_pass(self):
        quote = "sales to one direct customer represented 22% of total revenue"
        self.assertTrue(verify_quote(quote, CONCENTRATION))
        self.assertTrue(verify_quote(quote.upper().replace(" ", "   "), CONCENTRATION))

    def test_curly_quotes_and_dashes_are_normalized(self):
        text = "The Company’s products — including chips — face export licensing requirements in China."
        self.assertTrue(verify_quote("The Company's products - including chips - face export licensing requirements", text))

    def test_ellipsis_segments_each_must_match(self):
        quote = "sales to one direct customer represented 22% ... another direct customer represented 14% of total revenue"
        self.assertTrue(verify_quote(quote, CONCENTRATION))
        bad = "sales to one direct customer represented 22% ... another customer represented 40% of total revenue"
        self.assertFalse(verify_quote(bad, CONCENTRATION))

    def test_near_verbatim_passes_only_with_fuzzy(self):
        quote = "sales to one customer represented 22% of total revenue and sales to another direct customer represented 14%"
        self.assertTrue(verify_quote(quote, CONCENTRATION))
        self.assertFalse(verify_quote(quote, CONCENTRATION, allow_fuzzy=False))

    def test_fabricated_and_degenerate_quotes_fail(self):
        self.assertFalse(verify_quote("management believes the outcome will not have a material adverse effect", CONCENTRATION))
        self.assertFalse(verify_quote("22% of", CONCENTRATION))  # too short to be evidence
        self.assertFalse(verify_quote(None, CONCENTRATION))
        self.assertFalse(verify_quote("sales to one direct customer represented 22%", None))


LITIGATION = (
    "Based on currently available information, we do not expect the outcome of these matters to have a "
    "material adverse effect on our financial position. Revenue in the segment may decrease in fiscal 2027."
)


class TestMeaningChanges(unittest.TestCase):
    def test_a_dropped_negation_is_rejected_whatever_its_coverage(self):
        # Also proves the quote's ends must line up: a window starting at "expect" would leave out "not".
        quote = "we expect the outcome of these matters to have a material adverse effect on our financial position"
        self.assertIsNone(match_quote(quote, LITIGATION))

    def test_an_added_negation_is_rejected(self):
        quote = "Revenue in the segment may not decrease in fiscal 2027"
        self.assertIsNone(match_quote(quote, LITIGATION))

    def test_a_swapped_modal_or_direction_is_rejected(self):
        self.assertIsNone(match_quote("Revenue in the segment will decrease in fiscal 2027", LITIGATION))
        self.assertIsNone(match_quote("Revenue in the segment may increase in fiscal 2027", LITIGATION))

    def test_a_harmless_difference_passes_and_shows_the_filing_text(self):
        quote = "we do not expect the outcome of the matters to have a material adverse effect on our financial position"
        self.assertEqual(
            match_quote(quote, LITIGATION),
            "we do not expect the outcome of these matters to have a material adverse effect on our financial position",
        )

    def test_a_near_verbatim_span_keeps_the_filing_case_and_symbols(self):
        self.assertEqual(
            match_quote(NEAR, CONCENTRATION),
            "sales to one direct customer represented 22% of total revenue and sales to another direct customer represented 14%",
        )

    def test_an_exact_match_returns_the_original_text_not_the_lowercased_one(self):
        text = "The Company’s products — including chips — face export\n licensing requirements in China."
        self.assertEqual(
            match_quote("the company's products - including chips - face export licensing requirements", text),
            "The Company’s products — including chips — face export licensing requirements",
        )
        self.assertEqual(match_quote("a $4.5 billion charge was recorded in the quarter", "We said a $4.5 billion charge was recorded in the quarter."),
                         "a $4.5 billion charge was recorded in the quarter")

    def test_ellipsis_segments_must_be_in_order_and_return_both_spans(self):
        quote = "Sales to one direct customer represented 22% ... another direct customer represented 14% of total revenue"
        self.assertEqual(
            match_quote(quote, CONCENTRATION),
            "sales to one direct customer represented 22% … another direct customer represented 14% of total revenue",
        )
        backwards = "another direct customer represented 14% of total revenue ... sales to one direct customer represented 22%"
        self.assertIsNone(match_quote(backwards, CONCENTRATION))


    def test_a_quote_cut_mid_word_shows_the_whole_filing_word(self):
        self.assertEqual(
            match_quote("ales to one direct customer represented 22% of total reve", CONCENTRATION),
            "sales to one direct customer represented 22% of total revenue",
        )

    def test_the_span_closes_its_bracket_and_keeps_the_sentence_end(self):
        text = "Risks include government regulation (such as regulation of competition); and more. Demand may fall."
        self.assertEqual(match_quote("government regulation (such as regulation of competition", text),
                         "government regulation (such as regulation of competition)")
        self.assertEqual(match_quote("Risks include government regulation such as regulation of competition and more.", text),
                         "Risks include government regulation (such as regulation of competition); and more.")

    def test_a_cut_number_never_stands_for_a_longer_one(self):
        self.assertIsNone(match_quote("another direct customer represented 1", CONCENTRATION))

class TestNumericSupport(unittest.TestCase):
    def test_numbers_must_appear_in_evidence(self):
        self.assertTrue(numbers_supported("Two direct customers at 22% and 14% of revenue", [CONCENTRATION]))
        self.assertFalse(numbers_supported("One customer is 35% of revenue", [CONCENTRATION]))
        self.assertTrue(numbers_supported("A $4,500.0 million charge", ["we incurred a $4500 million charge"]))
        self.assertTrue(numbers_supported(None, [CONCENTRATION]))
        self.assertTrue(numbers_supported("Most revenue comes from few customers", [CONCENTRATION]))


class TestFindQuoteChunk(unittest.TestCase):
    def test_claimed_chunk_accepts_a_near_verbatim_quote(self):
        pool = _pool(("a", UNRELATED), ("b", CONCENTRATION))
        match = find_quote_chunk(NEAR, "b", pool)
        self.assertEqual(match.chunk["chunk_id"], "b")
        self.assertIn("one direct customer", match.span)

    def test_other_chunks_accept_only_exact_quotes(self):
        pool = _pool(("a", UNRELATED), ("b", CONCENTRATION))
        self.assertIsNone(find_quote_chunk(NEAR, "a", pool))
        self.assertEqual(find_quote_chunk(EXACT, "a", pool).chunk["chunk_id"], "b")

    def test_unknown_claimed_chunk_falls_back_to_the_pool(self):
        self.assertEqual(find_quote_chunk(EXACT, "missing", _pool(("b", CONCENTRATION))).chunk["chunk_id"], "b")

    def test_first_exact_match_in_pool_order_wins(self):
        pool = _pool(("x", CONCENTRATION), ("y", CONCENTRATION))
        self.assertEqual(find_quote_chunk(EXACT, "", pool).chunk["chunk_id"], "x")

    def test_fabricated_quote_and_empty_pool_find_nothing(self):
        fabricated = "management expects no material adverse effect from these customers at all"
        self.assertIsNone(find_quote_chunk(fabricated, "b", _pool(("b", CONCENTRATION))))
        self.assertIsNone(find_quote_chunk(EXACT, "b", {}))
