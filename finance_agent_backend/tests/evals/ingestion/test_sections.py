"""Step 16: each key item is stored, complete and under its own label."""

import unittest

from evals.ingestion.html_sections import HtmlSection
from evals.ingestion.sections import REQUIRED_ITEMS, check_sections, grade_item, points_inside


def _section(item, text, count=None):
    return HtmlSection(item, count if count is not None else len(text.split()), text)


def _status(result):
    return result.detail.split(":")[0]


BUSINESS = _section("1", "Item 1. Business " + "word " * 1000)


class GradeItemTests(unittest.TestCase):
    def test_a_fully_stored_item_passes_with_its_share(self):
        result = grade_item("1", BUSINESS, 1000)

        self.assertTrue(result.passed)
        self.assertEqual((_status(result), result.shown), ("STORED", "99%"))

    def test_lost_text_below_95_percent_fails_and_never_reads_as_95(self):
        result = grade_item("8", _section("8", "x", 10_000), 9_490)

        self.assertFalse(result.passed)
        self.assertEqual((_status(result), result.shown), ("PARTIAL", "94% PART"))

    def test_more_than_the_html_passes_and_shows_the_share(self):
        result = grade_item("1", _section("1", "x", 1000), 1050)

        self.assertTrue(result.passed)
        self.assertEqual(result.shown, "105%")

    def test_nothing_stored_under_the_label_is_missing(self):
        result = grade_item("7", _section("7", "x", 5000), 0)

        self.assertFalse(result.passed)
        self.assertEqual(_status(result), "MISSING")

    def test_a_pointer_to_a_note_passes_even_when_the_pointer_line_was_not_stored(self):
        pointer = _section("3", "ITEM 3. LEGAL PROCEEDINGS Refer to Note 15 – Contingencies of the Notes to Financial "
                                "Statements (Part II, Item 8 of this Form 10-K) for information regarding legal proceedings.")

        result = grade_item("3", pointer, 0)

        self.assertTrue(result.passed)
        self.assertEqual((_status(result), result.shown), ("REFERENCED", "REF"))

    def test_every_usual_pointer_verb_is_read_as_a_pointer(self):
        for verb in ("is provided in", "is described in", "is disclosed in", "can be found in", "is reported in",
                     "is included in", "is discussed in", "is contained in"):
            with self.subTest(verb=verb):
                pointer = _section("3", f"ITEM 3. LEGAL PROCEEDINGS Information pertaining to legal proceedings {verb} "
                                        "Note 15, \"Legal Proceedings and Contingencies\" to the Consolidated Financial Statements.")

                self.assertEqual(grade_item("3", pointer, 0).shown, "REF")

    def test_a_pointer_outside_the_numbered_items_fails(self):
        pointer = _section("8", "Item 8. Financial Statements and Supplementary Data The index to Financial Statements "
                                "and Supplementary Data is presented in the Financial Table of Contents.")

        result = grade_item("8", pointer, 0)

        self.assertFalse(result.passed)
        self.assertEqual(result.shown, "UNPLACED")

    def test_a_long_section_mentioning_a_note_is_not_a_pointer(self):
        long_section = _section("3", "Item 3. Legal Proceedings see Note 12. " + "word " * 300)

        self.assertEqual(_status(grade_item("3", long_section, 0)), "MISSING")

    def test_the_classic_one_line_pointers_stay_referenced(self):
        for item, text in (
            ("3", "ITEM 3. LEGAL PROCEEDINGS The information set forth in Note 16 to the consolidated financial statements "
                  "is incorporated herein by reference."),
            ("8", "Item 8. Financial Statements and Supplementary Data The information required by this item is included "
                  "in Item 15."),
        ):
            with self.subTest(item=item):
                result = grade_item(item, _section(item, text), 0)

                self.assertTrue(result.passed)
                self.assertEqual(result.shown, "REF")

    def test_a_substantive_item_with_a_pointer_sentence_is_graded_on_its_stored_words(self):
        patent_suit = _section("3", "ITEM 3. LEGAL PROCEEDINGS In March 2021 a competitor filed a patent infringement suit "
                                    "against the company in the District of Delaware alleging that several of its products "
                                    "infringe three patents and seeking $2 billion in damages. The company believes the claims "
                                    "are without merit, has filed counterclaims challenging the validity of the patents and "
                                    "intends to defend itself vigorously. Trial is scheduled for the second half of next "
                                    "year. The matter is described in Note 14.")

        missing = grade_item("3", patent_suit, 0)
        stored = grade_item("3", patent_suit, patent_suit.words)

        self.assertFalse(missing.passed)
        self.assertEqual(_status(missing), "MISSING")
        self.assertEqual((_status(stored), stored.passed), ("STORED", True))

    def test_a_section_the_answer_key_resolved_through_a_pointer_is_graded_on_its_stored_words(self):
        resolved = HtmlSection("3", 60, "Legal Proceedings are described in Note 14 to the consolidated financial "
                                        "statements.", located_by="pointer")

        missing = grade_item("3", resolved, 0)
        partial = grade_item("3", resolved, 20)

        self.assertFalse(missing.passed)
        self.assertEqual(_status(missing), "MISSING")
        self.assertEqual(_status(partial), "PARTIAL")
        self.assertEqual(_status(grade_item("3", resolved, 60)), "STORED")

    def test_a_pointer_to_a_quoted_section_never_found_stays_unplaced(self):
        unresolved = HtmlSection("3", 12, "See the section titled Legal Matters.", located_by="unresolved")

        self.assertEqual(grade_item("3", unresolved, 0).shown, "UNPLACED")

    def test_no_heading_in_the_html_is_unverified_when_something_is_stored_else_fails(self):
        self.assertEqual(_status(grade_item("1A", None, 5000)), "UNVERIFIED")
        self.assertIsNone(grade_item("1A", None, 5000).passed)
        self.assertEqual(_status(grade_item("1A", None, 0)), "NOT FOUND")
        self.assertFalse(grade_item("1A", None, 0).passed)


class PointsInsideTests(unittest.TestCase):
    def test_targets_inside_the_numbered_items(self):
        for text in (
            "The material set forth in the section titled Legal Proceedings in Note 16 of our Notes is incorporated herein by reference.",
            "See Item 8 of Part II, Financial Statements and Supplementary Data.",
            "Certain legal proceedings are discussed in Note 22 and are hereby incorporated by reference.",
            "The information required by this Item is set forth in our Consolidated Financial Statements and Notes thereto.",
            "The information is incorporated by reference to the discussion in the Analysis of Financial Condition, "
            "Liquidity, Capital Resources and Market Risk section within MD&A.",
            "Not applicable.",
        ):
            with self.subTest(text=text[:40]):
                self.assertTrue(points_inside(_section("3", text)))

    def test_a_named_part_outside_the_items_is_not_placed_even_when_the_item_title_repeats(self):
        text = ("Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations The index to "
                "Management's Discussion and Analysis of Financial Condition and Results of Operations is presented in "
                "the Financial Table of Contents.")

        self.assertFalse(points_inside(_section("7", text)))


class CheckSectionsTests(unittest.TestCase):
    def test_one_check_per_required_item_reading_stored_text_by_label(self):
        results = check_sections({"1": _section("1", "x", 3)}, {"Item 1": "We make widgets", "Cover Page": "Form 10-K"})

        self.assertEqual([r.check for r in results], [f"item_{i.lower()}" for i in REQUIRED_ITEMS])
        self.assertEqual(results[0].shown, "100%")
        self.assertEqual([_status(r) for r in results[1:]], ["NOT FOUND"] * 5)


if __name__ == "__main__":
    unittest.main()
