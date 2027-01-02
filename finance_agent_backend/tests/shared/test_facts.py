"""Prose figures as slots: facts are formatted by code, a figure outside a slot (or a verified quote) drops its
sentence, and the kept text is returned filled and in slot form."""

import json
import unittest

from app.agents.shared.facts import (
    Fact,
    FactList,
    fill_slots,
    format_fact,
    format_value,
    has_support,
    merge_facts,
    render_fact_block,
    mislabelled,
    render_repair_prompt,
    screen_and_fill,
    screen_fields,
)

GUIDANCE = "We expect revenue growth of 10% to 12% in fiscal 2026, driven by data center demand and new products."


def _facts() -> FactList:
    facts = FactList()
    facts.add_period("revenue", "Revenue", 2025, 68_593.0, "usd_m")
    facts.add_period("revenue", "Revenue", 2024, 60_000.0, "usd_m")
    facts.add_period("operating_margin_pct", "Operating margin", 2025, 31.25, "pct")
    facts.add_period("operating_margin_pct", "Operating margin", 2024, 30.05, "pct")
    facts.add_change("revenue", "Revenue", 2025, 2024)
    facts.add_change("operating_margin_pct", "Operating margin", 2025, 2024)
    facts.add("net_debt", "Net debt", None, "usd_m")
    return facts


class TestFormatting(unittest.TestCase):
    def test_small_large_and_boundary_values_keep_their_meaning(self):
        cases = [(0.04, "x", "0.04x"), (0.03, "pct", "0.03%"), (1234.5, "pct", "1,234.5%"), (2.6, "shares_m", "2.6M"),
                 (0.004, "usd_per_share", "$0.0040"), (-0.004, "usd_per_share", "-$0.0040"), (99.96, "usd_m", "$100M"),
                 (999.97, "usd_m", "$1.0B"), (999_960.0, "usd_m", "$1.0T"), (15_634.0, "shares_m", "15,634M")]
        for value, unit, text in cases:
            with self.subTest(value=value, unit=unit):
                self.assertEqual(format_value(value, unit), text)

    def test_code_written_prose_uses_the_slot_format(self):
        self.assertEqual((format_value(716_924.0, "usd_m"), format_value(-54_178.0, "usd_m"), format_value(11.16, "pct")),
                         ("$716.9B", "-$54.2B", "11.2%"))

    def test_each_unit_has_one_format(self):
        cases = [
            ("usd_m", 68_593.0, "$68.6B"), ("usd_m", 512.4, "$512M"), ("usd_m", 4.46, "$4.5M"), ("usd_m", 0.0, "$0"),
            ("usd_m", -1_234.0, "-$1.2B"), ("usd_m", 3_500_000.0, "$3.5T"), ("pct", 31.25, "31.2%"),
            ("bps", 120.0, "+120 bps"), ("bps", -80.4, "-80 bps"), ("x", 23.46, "23.5x"),
            ("usd_per_share", 185.4, "$185.40"), ("shares_m", 15_204.3, "15,204M"), ("days", -71.14, "-71.1"),
            ("number", 1.124, "1.12"),
        ]
        for unit, value, expected in cases:
            self.assertEqual(format_fact(Fact("f", "F", value, unit)), expected, unit)


class TestFactList(unittest.TestCase):
    def test_changes_are_bps_for_percent_lines_and_percent_for_money_lines(self):
        facts = _facts()
        self.assertAlmostEqual(facts.get("operating_margin_pct_change_FY2025").value, 120.0)
        self.assertEqual(facts.get("operating_margin_pct_change_FY2025").unit, "bps")
        self.assertAlmostEqual(facts.get("revenue_change_FY2025").value, 14.3216667, places=5)
        self.assertEqual(facts.get("revenue_change_FY2025").unit, "pct")

    def test_no_change_without_both_years_or_on_a_zero_base(self):
        facts = FactList()
        facts.add_period("revenue", "Revenue", 2025, 10.0, "usd_m")
        facts.add_change("revenue", "Revenue", 2025, 2024)
        facts.add_period("other_income", "Other income", 2025, 5.0, "usd_m")
        facts.add_period("other_income", "Other income", 2024, 0.0, "usd_m")
        facts.add_change("other_income", "Other income", 2025, 2024)
        self.assertNotIn("revenue_change_FY2025", facts)
        self.assertNotIn("other_income_change_FY2025", facts)

    def test_missing_values_are_never_facts(self):
        facts = _facts()
        facts.add("nan_line", "NaN", float("nan"), "usd_m")
        self.assertNotIn("net_debt", facts)
        self.assertNotIn("nan_line", facts)

    def test_one_id_with_two_values_keeps_the_first_and_never_raises(self):
        a, b = FactList(), FactList()
        a.add("wacc_pct", "WACC", 9.1, "pct")
        b.add("wacc_pct", "WACC", 9.1, "pct")
        self.assertEqual(len(merge_facts(a, b, None)), 1)
        b2 = FactList()
        b2.add("wacc_pct", "WACC", 8.7, "pct")
        with self.assertLogs("finance_agent.agents.shared.facts", "ERROR"):
            merged = merge_facts(a, b2)
        self.assertEqual(merged.get("wacc_pct").value, 9.1)

    def test_no_percent_change_on_a_loss_base_or_beyond_ten_fold(self):
        facts = FactList()
        for line, before, now in (("loss", -50.0, 20.0), ("jump", 1.0, 500.0), ("steady", 100.0, 120.0)):
            facts.add_period(line, line, 2024, before, "usd_m")
            facts.add_period(line, line, 2025, now, "usd_m")
            facts.add_change(line, line, 2025, 2024)
        self.assertNotIn("loss_change_FY2025", facts)
        self.assertNotIn("jump_change_FY2025", facts)
        self.assertAlmostEqual(facts.get("steady_change_FY2025").value, 20.0)

    def test_the_prompt_block_shows_each_slot_and_value(self):
        block = render_fact_block(_facts())
        self.assertIn("{revenue_FY2025}: Revenue, FY2025 = $68.6B", block)
        self.assertIn("{operating_margin_pct_change_FY2025}: Operating margin, change FY2024 to FY2025 = +120 bps", block)


class TestScreenAndFill(unittest.TestCase):
    def test_a_connector_after_a_removed_sentence_is_dropped(self):
        text = "Operating income was $21.4B. However, revenue reached {revenue_FY2025}. Also, margins held."
        result = screen_and_fill(text, _facts())
        self.assertEqual(result.text, "Revenue reached $68.6B. Also, margins held.")
        self.assertEqual(result.dropped_sentences, ("Operating income was $21.4B.",))

    def test_a_bold_label_on_a_removed_sentence_moves_to_the_next_kept_one(self):
        text = "**Earnings Quality** Operating income was $21.4B. Additionally, revenue reached {revenue_FY2025}."
        self.assertEqual(screen_and_fill(text, _facts()).text, "**Earnings Quality** Revenue reached $68.6B.")

    def test_slots_are_filled_and_the_template_is_kept(self):
        text = "Revenue reached {revenue_FY2025}, up {revenue_change_FY2025}. Operating margin moved {operating_margin_pct_change_FY2025}."
        result = screen_and_fill(text, _facts())
        self.assertEqual(result.text, "Revenue reached $68.6B, up 14.3%. Operating margin moved +120 bps.")
        self.assertEqual(result.template, text)
        self.assertEqual(result.dropped, 0)

    def test_a_typed_figure_drops_its_sentence(self):
        text = "Revenue reached {revenue_FY2025}. Operating income was $21.4B. Margins held."
        result = screen_and_fill(text, _facts())
        self.assertEqual(result.text, "Revenue reached $68.6B. Margins held.")
        self.assertEqual(result.dropped, 1)

    def test_an_unknown_or_missing_slot_drops_its_sentence(self):
        result = screen_and_fill("Net debt was {net_debt}. Revenue was {revenue_FY2023}. Revenue was {revenue_FY2025}.", _facts())
        self.assertEqual((result.text, result.dropped), ("Revenue was $68.6B.", 2))

    def test_a_figure_in_a_verified_quote_is_kept_and_an_unverified_one_is_not(self):
        kept = 'Management "expect revenue growth of 10% to 12% in fiscal 2026". Revenue was {revenue_FY2025}.'
        self.assertEqual(screen_and_fill(kept, _facts(), [GUIDANCE]).dropped, 0)
        invented = 'Management "expect revenue growth of 15% to 18% in fiscal 2026". Revenue was {revenue_FY2025}.'
        self.assertEqual(screen_and_fill(invented, _facts(), [GUIDANCE]).text, "Revenue was $68.6B.")
        self.assertEqual(screen_and_fill(kept, _facts()).dropped, 1)  # no chunk shown: no quote can verify

    def test_years_and_small_counts_are_not_figures(self):
        text = "Over the 5-year history to FY2025, Item 7 cites 3 drivers."
        self.assertEqual(screen_and_fill(text, _facts()).text, text)

    def test_a_doubled_symbol_next_to_a_slot_is_removed(self):
        self.assertEqual(screen_and_fill("Revenue was ${revenue_FY2025}; margin {operating_margin_pct_FY2025}%.", _facts()).text,
                         "Revenue was $68.6B; margin 31.2%.")

    def test_a_symbol_that_does_not_fit_the_slot_unit_drops_the_sentence(self):
        for text in ("Margin was ${operating_margin_pct_FY2025}.", "Revenue was {revenue_FY2025}%.",
                     "Margin moved {operating_margin_pct_change_FY2025} bps.", "Revenue was {revenue_FY2025}x."):
            with self.subTest(text=text):
                self.assertEqual(screen_and_fill(text, _facts()).dropped, 1)

    def test_bullets_and_bold_labels_keep_their_shape(self):
        text = "**Earnings Quality** Revenue was {revenue_FY2025}. It grew 9.9%.\n\n- Margin {operating_margin_pct_FY2025}.\n- Up 4.2%."
        result = screen_and_fill(text, _facts())
        self.assertEqual(result.text, "**Earnings Quality** Revenue was $68.6B.\n\n- Margin 31.2%.")
        self.assertEqual(result.dropped, 2)

    def test_empty_text(self):
        self.assertEqual(screen_and_fill(None, _facts()), screen_and_fill("  ", _facts()))


class TestRepair(unittest.TestCase):
    TEXTS = {
        "a": "Revenue reached $68.6B. Margins held.",
        "b": "Operating margin was 31.2% and rose 120 bps.",
    }

    def _repair(self, rewrites):
        calls = []

        def repair(prompt):
            calls.append(prompt)
            return json.dumps({"rewrites": rewrites})
        return screen_fields(self.TEXTS, _facts(), repair=repair), calls

    def test_one_call_rewrites_the_removed_sentences_and_they_pass_the_same_screen(self):
        results, calls = self._repair([
            "Revenue reached {revenue_FY2025}.",
            "Operating margin was {operating_margin_pct_FY2025} and moved {operating_margin_pct_change_FY2025}.",
        ])
        self.assertEqual(len(calls), 1)
        self.assertIn("1. Revenue reached $68.6B.", calls[0])
        self.assertIn("{revenue_FY2025}: Revenue, FY2025 = $68.6B", calls[0])
        self.assertEqual(results["a"].text, "Revenue reached $68.6B. Margins held.")
        self.assertEqual(results["a"].template, "Revenue reached {revenue_FY2025}. Margins held.")
        self.assertEqual(results["b"].text, "Operating margin was 31.2% and moved +120 bps.")

    def test_a_rewrite_that_still_types_a_figure_is_removed_again(self):
        results, _ = self._repair(["Revenue reached $68.6B.", ""])
        self.assertEqual(results["a"].text, "Margins held.")
        self.assertEqual(results["b"].text, "")

    def test_an_unusable_reply_keeps_the_first_screen(self):
        results, _ = self._repair(["only one"])
        self.assertEqual(results["a"].text, "Margins held.")

    def test_no_call_when_nothing_was_removed(self):
        calls = []
        screen_fields({"a": "Revenue reached {revenue_FY2025}."}, _facts(), repair=lambda p: calls.append(p) or "{}")
        self.assertEqual(calls, [])

    def test_a_failed_call_keeps_the_first_screen(self):
        def fail(prompt):
            raise RuntimeError("timeout")
        with self.assertLogs("finance_agent.agents.shared.facts", "WARNING"):
            self.assertEqual(screen_fields(self.TEXTS, _facts(), repair=fail)["a"].text, "Margins held.")

    def test_the_prompt_numbers_the_sentences(self):
        prompt = render_repair_prompt(["One $1B.", "Two 5%."], _facts())
        self.assertIn("exactly 2 strings", prompt)
        self.assertIn("2. Two 5%.", prompt)


class TestCounts(unittest.TestCase):
    """What the first screen removed, by cause; a repair changes only `lost`."""

    TEXTS = {"a": "Revenue reached $68.6B. Revenue reached $71.2B. Margins held.", "b": "Growth was {growth_FY2031}."}

    def _counts(self, text, sources=()):
        return screen_and_fill(text, _facts(), sources).counts

    def test_a_right_figure_typed_by_hand_is_not_an_invented_one(self):
        counts = self._counts("Revenue reached $68.6 billion. Margins were 31.2%. Revenue reached $71.2B. Margins held.")
        self.assertEqual((counts.sentences, counts.known_figures, counts.invented_figures), (4, 2, 1))
        self.assertEqual((counts.removed, counts.invented, counts.lost), (3, 1, 3))

    def test_a_percent_never_stands_for_an_amount_and_one_wrong_figure_is_enough(self):
        self.assertEqual(self._counts("Margins were 68.6%.").invented_figures, 1)
        self.assertEqual(self._counts("Revenue rose from $60.0B to $71.2B.").invented_figures, 1)
        self.assertEqual(self._counts("Margins were about eight percent.").invented_figures, 1)

    def test_a_figure_from_the_filing_text_shown_is_known_without_quotation_marks(self):
        self.assertEqual(self._counts("Management expects 10% to 12% growth.", (GUIDANCE,)).known_figures, 1)
        self.assertEqual(self._counts("Management expects 10% to 12% growth.").invented_figures, 1)

    def test_a_figure_copied_from_the_prompt_is_not_invented_and_is_still_removed(self):
        result = screen_and_fill("Fair value falls to $142.10.", _facts(), prompt="| WACC 9% | $142.10 |")
        self.assertEqual((result.text, result.counts.known_figures, result.counts.invented_figures), ("", 1, 0))

    def test_an_unknown_slot_and_a_doubled_unit_have_their_own_cause(self):
        counts = self._counts("Growth was {growth_FY2031}. It moved {operating_margin_pct_change_FY2025} bps.")
        self.assertEqual((counts.unknown_slots, counts.other, counts.invented), (1, 1, 1))

    def test_a_repair_lowers_only_the_lost_sentences(self):
        rewrites = ["Revenue reached {revenue_FY2025}.", "", "Growth was strong."]
        results = screen_fields(self.TEXTS, _facts(), repair=lambda p: json.dumps({"rewrites": rewrites}))
        a, b = results["a"].counts, results["b"].counts
        self.assertEqual((a.sentences, a.known_figures, a.invented_figures, a.lost), (3, 1, 1, 1))  # one blanked
        self.assertEqual((b.sentences, b.unknown_slots, b.lost), (1, 1, 0))

    def test_a_failed_repair_or_a_swapped_figure_leaves_every_removed_sentence_lost(self):
        def fail(prompt):
            raise RuntimeError("timeout")
        self.assertEqual(screen_fields(self.TEXTS, _facts(), repair=fail)["a"].counts.lost, 2)
        swapped = json.dumps({"rewrites": ["Revenue reached {revenue_FY2024}.", "", ""]})
        self.assertEqual(screen_fields(self.TEXTS, _facts(), repair=lambda p: swapped)["a"].counts.lost, 2)


class TestWordFacts(unittest.TestCase):
    """Ratings fill to their words; a quote's slot fills to its citation marker only."""

    def setUp(self):
        self.facts = _facts()
        self.facts.add_words("stance", "Valuation stance", "Overvalued")
        self.facts.add_words("quote_1", "Filing quote on demand", GUIDANCE, source=("quote", "c1", GUIDANCE), marker_only=True)

    def test_a_rating_fills_and_a_quote_leaves_its_marker_on_the_word_before(self):
        result = screen_and_fill("The stock is {stance}. Management expects growth {quote_1}.", self.facts)
        self.assertEqual(result.text, "The stock is Overvalued. Management expects growth.")
        cited = fill_slots(result.template, self.facts, after=lambda fact: "[1]" if fact.source else "")
        self.assertEqual(cited, "The stock is Overvalued. Management expects growth[1].")

    def test_the_prompt_shows_the_quote_and_an_empty_text_is_never_offered(self):
        self.assertIn(f'{{quote_1}}: Filing quote on demand = "{GUIDANCE}"', render_fact_block(self.facts))
        self.facts.add_words("blank", "Blank", "  ")
        self.assertNotIn("blank", self.facts)

    def test_a_symbol_on_a_rating_drops_the_sentence(self):
        self.assertEqual(screen_and_fill("It is {stance}%.", self.facts).text, "")

    def test_two_texts_for_one_id_keep_the_first(self):
        with self.assertLogs("finance_agent.agents.shared.facts", "ERROR"):
            self.facts.add_words("stance", "Valuation stance", "Undervalued")
        self.assertEqual(format_fact(self.facts.get("stance")), "Overvalued")

    def test_grounded_rejects_an_invented_quote_and_a_sentence_resting_on_nothing(self):
        text = ('The filing says "customers will never leave our platform". It cites "data center demand and new '
                'products". Everyone loves the brand. It is {stance}.')
        self.assertEqual(screen_and_fill(text, self.facts, [GUIDANCE]).dropped, 0)
        grounded = screen_and_fill(text, self.facts, [GUIDANCE], grounded=True)
        self.assertEqual(grounded.text, 'It cites "data center demand and new products". It is Overvalued.')

    def test_a_quotation_of_two_sentences_is_kept_or_dropped_whole(self):
        printed = "Our platform joins storage and data control. It replaces several separate tools."
        text = f'It is {{stance}}. The filing says: "{printed}" It is {{stance}}.'
        kept = screen_and_fill(text, self.facts, [printed], grounded=True)
        self.assertEqual((kept.dropped, kept.text.count('"')), (0, 2))
        dropped = screen_and_fill(text, self.facts, ["Another filing text entirely."], grounded=True)
        self.assertEqual(dropped.text, "It is Overvalued.")
        self.assertEqual(screen_and_fill('An open " mark. It is {stance}.', self.facts, grounded=True).text,
                         "It is Overvalued.")

    def test_grounded_asks_the_repair_for_the_missing_slot(self):
        prompts = []

        def repair(prompt):
            prompts.append(prompt)
            return json.dumps({"rewrites": ["The stock is {stance}."]})

        result = screen_fields({"a": "The stock is overvalued."}, self.facts, repair=repair, grounded=True)["a"]
        self.assertEqual((result.text, result.dropped), ("The stock is Overvalued.", 0))
        self.assertIn("carried no slot at all", prompts[0])

    def _lines(self):
        facts = FactList()
        for year, value in ((2024, 60.0), (2025, 80.0)):
            facts.add_period("services_and_other", "Services and other revenue line, revenue", year, value, "usd_m",
                             subject="Services and other")
            facts.add_period("cars", "Car sales revenue line, revenue", year, value * 9, "usd_m", subject="Car sales")
            facts.add_period("pay", "Stock-based compensation", year, value / 2, "usd_m")
        facts.add_change("services_and_other", "Services and other", 2025, 2024)
        facts.add_change("pay", "Stock-based compensation", 2025, 2024)
        return facts

    def test_a_figure_under_another_lines_name_is_mislabelled(self):
        facts = self._lines()
        for sentence, wrong in (
            ("The best seller is car sales, which made {services_and_other_FY2025}.", True),
            ("It made {cars_FY2025}.", True),
            ("The best seller is car sales, which made {cars_FY2025}, against {services_and_other_FY2025} for services.", False),
            ("Services moved {services_and_other_change_FY2025}.", False),
            ("Stock-based compensation was {pay_FY2025}.", False),
        ):
            self.assertEqual(mislabelled(sentence, facts), wrong, sentence)

    def test_a_figure_under_another_year_is_mislabelled(self):
        facts = self._lines()
        for sentence, wrong in (
            ("Pay was {pay_FY2024} in FY2025.", True),
            ("In FY2025, pay was {pay_FY2024}.", True),
            ("Pay was {pay_FY2025} in FY2025, compared to {pay_FY2024} in FY2024.", False),
            ("Pay in FY2025 was {pay_FY2025}, up from {pay_FY2024}.", False),
            ("Pay moved {pay_change_FY2025} from FY2024 to FY2025.", False),
            ("Pay moved {pay_change_FY2025} from FY2023 to FY2024.", True),
            ("From FY2023 to FY2024, pay moved {pay_change_FY2025}.", True),
            ("Pay moved {pay_change_FY2025} compared to FY2024.", False),
        ):
            self.assertEqual(mislabelled(sentence, facts), wrong, sentence)
        self.assertEqual(screen_and_fill("Pay was {pay_FY2024} in FY2025.", facts, grounded=True).text, "")

    def test_a_change_needs_a_quote_to_have_a_cause(self):
        facts = self._lines()
        facts.add_words("quote_1", "Quote", "Pay rose because we hired more engineers.", marker_only=True)
        for sentence, kept in (
            ("Pay moved {pay_change_FY2025}, driven by a {services_and_other_change_FY2025} change in services.", False),
            ("Pay moved {pay_change_FY2025} due to hiring {quote_1}.", True),
            ('Pay moved {pay_change_FY2025} due to hiring: "Pay rose because we hired more engineers."', True),
            ("Pay moved {pay_change_FY2025} while services moved {services_and_other_change_FY2025}.", True),
            ("Pay is high because it was {pay_FY2025}.", True),
        ):
            result = screen_and_fill(sentence, facts, ["Pay rose because we hired more engineers."], grounded=True)
            self.assertEqual(bool(result.text), kept, sentence)

    def test_a_number_may_be_typed_only_beside_the_quote_that_holds_it(self):
        facts = FactList()
        facts.add_words("quote_1", "Quote", "Exports were approximately 88% of our total net sales.", marker_only=True)
        self.assertEqual(screen_and_fill("Exports are 88% of sales {quote_1}.", facts, grounded=True).dropped, 0)
        for text in ("Exports are 87% of sales {quote_1}.", "Exports are 88% of sales.", "Exports are $88 of sales {quote_1}."):
            self.assertEqual(screen_and_fill(text, facts, grounded=True).text, "", text)
        self.assertEqual(screen_and_fill("Exports are 88% of sales {quote_1}.", facts).text, "")

    def test_a_repair_may_not_put_another_figure_in_place_of_the_typed_one(self):
        facts = self._lines()
        for typed, rewrite, kept in (
            ("Pay was $40M.", "Pay was {pay_FY2025}.", "Pay was $40.0M."),
            ("Pay was $45M.", "Pay was {pay_FY2025}.", ""),
            ("Pay was 40%.", "Pay was {pay_FY2025}.", ""),
            ("Pay was {pay_2025}.", "Pay was {pay_FY2025}.", "Pay was $40.0M."),
        ):
            with self.assertNoLogs("finance_agent", "WARNING"):  # a removed sentence is the check at work, not a fault
                result = screen_fields({"a": typed}, facts, repair=lambda _: json.dumps({"rewrites": [rewrite]}))["a"]
            self.assertEqual((result.text, result.dropped), (kept, 0 if kept else 1), typed)

    def test_a_unit_written_out_after_a_slot_drops_the_sentence(self):
        self.assertEqual(screen_and_fill("It moved {operating_margin_pct_change_FY2025} basis points.", self.facts).text, "")

    def test_support_is_a_known_slot_or_a_matching_quote(self):
        self.assertTrue(has_support("It is {stance}.", self.facts))
        self.assertTrue(has_support('It cites "data center demand and new products".', self.facts, [GUIDANCE]))
        self.assertFalse(has_support("The best-selling product is the phone.", self.facts, [GUIDANCE]))
