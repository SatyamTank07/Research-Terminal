"""The decision step: a strong LLM chooses among printed options for flagged picks only; code turns its choice into
keep / switch / gap, and a switch stands only when a maths check with unswitched picks confirms it."""

import json
import unittest
from dataclasses import replace

from app.agents.specialized.financial_auditor.context.tagged.confidence import Confidence, question_id, questions_for
from app.agents.specialized.financial_auditor.context.tagged.decide import (
    DECISION_NOT_RUN, Decision, apply_decisions, decide_filing, decision_prompt, read_decisions,
)
from app.agents.specialized.financial_auditor.context.tagged.options import build_options
from app.agents.specialized.financial_auditor.context.tagged.resolve import Status, resolve_filing
from tests.financial_auditor.context.tagged.trees import M, PERIOD_END, make_tree

IS = "income_statement"
P = PERIOD_END
REVENUE, COST = ("revenue", P), ("cost_of_revenue", P)


def full_tree():
    return make_tree({IS: [("Revenues", 1000), ("SalesRevenueNet", 990), ("CostOfRevenue", 600),
                           ("GrossProfit", 400)]}, chunk_markdown={IS: "| Revenues | 1,000 |"})


def setup(tree):
    results = resolve_filing(tree, (P,))
    return tree, results, build_options(tree, results)


def option_with(options, value):
    return next(o for o in options.options if not o.is_none and abs(o.value - value) < 1)


def make_wrong(results, options, key, value):
    """Pretend the resolver picked the printed option worth `value` for `key`."""
    option = option_with(options[key], value)
    results[key] = replace(results[key], value=option.value, chosen=option.candidate)
    options[key] = replace(options[key], ours_id=option.id)


FLAG = Confidence(0.4, None, True, "below cut-off", True)
CALM = Confidence(0.99, None, False, None, True)


def reply(*answers):
    return json.dumps({"answers": [{"id": question_id(*key), "reason": "r", "choice": choice}
                                   for key, choice in answers]})


class PromptTests(unittest.TestCase):
    def test_lists_only_flagged_fields_with_every_option_and_no_maths_or_status(self):
        tree, results, options = setup(full_tree())
        prompt = decision_prompt(tree, {REVENUE: options[REVENUE]})
        self.assertIn(question_id(*REVENUE), prompt)
        self.assertNotIn(question_id(*COST), prompt)
        for option in options[REVENUE].options:
            self.assertIn(f"[{option.id}]", prompt)
        for word in ("held", "broken", "picked", "rejected", "neighbouring row", "not checkable", "status"):
            self.assertNotIn(word, prompt.lower())

    def test_never_says_which_option_is_ours(self):
        tree, results, options = setup(full_tree())
        prompt = decision_prompt(tree, {REVENUE: options[REVENUE]})
        self.assertNotIn("our pick", prompt.lower())
        self.assertNotIn("current", prompt.lower())

    def test_the_reason_is_asked_for_before_the_choice(self):
        """A choice written first is not changed by the reason that follows it."""
        tree, results, options = setup(full_tree())
        form = decision_prompt(tree, {REVENUE: options[REVENUE]}).split("## Answer")[1]
        self.assertLess(form.index('"reason"'), form.index('"choice"'))


class CalculatedOptionTests(unittest.TestCase):
    """A calculated amount is shown with every part it is made of."""

    DEBT = ("short_term_debt", P)
    CALCULATED = "A calculated option lists its parts"

    def setup(self):
        current = {"parent": "LiabilitiesCurrentAbstract"}
        return setup(make_tree({"balance_sheet": [
            ("LiabilitiesCurrentAbstract", None), ("AccountsPayableCurrent", 150, current),
            ("ShortTermBorrowings", 20, {**current, "row_label": "Short-term debt"}),
            ("LongTermDebtAndCapitalLeaseObligationsCurrent", 60, {**current, "row_label": "Current maturities"}),
            ("LiabilitiesCurrent", 230, current), ("LongTermDebtNoncurrent", 800)]},
            notes={"LeaseNote": [("FinanceLeaseLiabilityCurrent", 10, {"duration": False, "chunk_id": "note",
                                                                      "row_label": "Finance leases"})]}))

    def test_every_part_with_its_sign_name_amount_and_place(self):
        tree, _, options = self.setup()
        prompt = decision_prompt(tree, {self.DEBT: options[self.DEBT]})
        self.assertIn("(FinanceLeaseLiabilityCurrent): 70,000,000\n"
                      "    + Short-term debt: 20,000,000 (printed in Balance sheet above; tag ShortTermBorrowings)\n"
                      "    + Current maturities: 60,000,000 (printed in Balance sheet above; "
                      "tag LongTermDebtAndCapitalLeaseObligationsCurrent)\n"
                      "    - Finance leases: 10,000,000 (printed in a note; tag FinanceLeaseLiabilityCurrent)\n- [", prompt)
        self.assertIn(self.CALCULATED, prompt)

    def test_a_reviewer_sees_how_an_amount_was_read_and_never_our_doubt(self):
        tree, results, _ = self.setup()
        chosen = replace(results[self.DEBT].chosen, reason="current debt less its finance leases", caution="our own doubt")
        results[self.DEBT] = replace(results[self.DEBT], chosen=chosen)
        options = {self.DEBT: build_options(tree, results)[self.DEBT]}
        for shown in (decision_prompt(tree, options), str(questions_for(options))):
            self.assertIn("current debt less its finance leases", shown)
            self.assertNotIn("doubt", shown)
        self.assertEqual(chosen.provenance, "current debt less its finance leases; our own doubt")

    def test_a_printed_amount_has_no_parts_and_the_prompt_says_nothing_of_calculations(self):
        tree, _, options = self.setup()
        prompt = decision_prompt(tree, {("long_term_debt", P): options[("long_term_debt", P)]})
        self.assertNotIn(self.CALCULATED, prompt)
        self.assertNotIn("(printed in", prompt)

    def test_parts_that_do_not_add_up_are_not_shown(self):
        tree, results, _ = self.setup()
        chosen = replace(results[self.DEBT].chosen, value=75 * M)
        results[self.DEBT] = replace(results[self.DEBT], value=75 * M, chosen=chosen)
        prompt = decision_prompt(tree, {self.DEBT: build_options(tree, results)[self.DEBT]})
        self.assertIn("75,000,000", prompt)
        self.assertNotIn(self.CALCULATED, prompt)
        self.assertNotIn("(printed in", prompt)

    def test_the_confidence_question_does_not_change(self):
        tree, _, options = self.setup()
        (question,) = questions_for({self.DEBT: options[self.DEBT]})
        self.assertNotIn("Current maturities: 60,000,000 (", str(question))

    def test_how_to_read_signs_is_told_only_when_an_option_is_calculated(self):
        tree, _, options = self.setup()
        rule = "Check the sign of every part against the row it is printed in"
        self.assertIn(rule, decision_prompt(tree, {self.DEBT: options[self.DEBT]}))
        other = ("long_term_debt", P)
        self.assertNotIn(rule, decision_prompt(tree, {other: options[other]}))

    def test_a_negative_part_shows_the_way_it_moves_the_total(self):
        tree, results, _ = self.setup()
        chosen = results[self.DEBT].chosen
        facts = tuple(replace(f, value=-f.value) if "Finance" in f.concept else f for f in chosen.facts)
        results[self.DEBT] = replace(results[self.DEBT], value=90 * M, chosen=replace(chosen, value=90 * M, facts=facts))
        prompt = decision_prompt(tree, {self.DEBT: build_options(tree, results)[self.DEBT]})
        self.assertIn("    + Finance leases: 10,000,000 (printed in a note", prompt)


class ReadTests(unittest.TestCase):
    def flagged(self):
        return {key: value for key, value in setup(full_tree())[2].items() if key in (REVENUE, COST)}

    def test_keep_switch_and_gap(self):
        flagged = self.flagged()
        ours = flagged[REVENUE].ours_id
        other = option_with(flagged[REVENUE], 990e6).id
        decisions = read_decisions(reply((REVENUE, ours), (COST, "gap")), flagged)
        self.assertEqual(decisions[REVENUE].action, "keep")
        self.assertEqual(decisions[COST].action, "gap")
        decisions = read_decisions(reply((REVENUE, other)), flagged)
        self.assertEqual(decisions[REVENUE], Decision("switch", other, "r"))

    def test_none_of_these_is_a_gap(self):
        flagged = self.flagged()
        none = flagged[REVENUE].options[-1].id
        self.assertEqual(read_decisions(reply((REVENUE, none)), flagged)[REVENUE].action, "gap")

    def test_unknown_option_and_missing_field_are_gaps(self):
        flagged = self.flagged()
        decisions = read_decisions(reply((REVENUE, "zz")), flagged)
        self.assertEqual(decisions[REVENUE].action, "gap")
        self.assertEqual(decisions[COST].action, "gap")

    def test_text_that_is_not_json_makes_every_flagged_pick_a_gap(self):
        decisions = read_decisions("I think revenue is fine.", self.flagged())
        self.assertEqual({d.action for d in decisions.values()}, {"gap"})

    def test_broken_json_loses_only_the_answers_it_garbled(self):
        flagged = self.flagged()
        ours = flagged[REVENUE].ours_id
        text = ('{"answers":[\n{"id":"%s","choice":"%s","reason":"top line"}\n\n{"id":"%s","choice":"gap"'
                % (question_id(*REVENUE), ours, question_id(*COST)))  # missing comma, then cut off
        decisions = read_decisions(text, flagged)
        self.assertEqual(decisions[REVENUE].action, "keep")
        self.assertEqual(decisions[COST].action, "gap")

    def test_json_inside_plain_text_is_read(self):
        flagged = self.flagged()
        text = "Here you go:\n" + reply((REVENUE, flagged[REVENUE].ours_id)) + "\nDone."
        self.assertEqual(read_decisions(text, flagged)[REVENUE].action, "keep")


class ApplyTests(unittest.TestCase):
    def test_a_switch_to_an_option_equal_to_ours_is_a_keep(self):
        tree, results, options = setup(full_tree())
        same = replace(options[REVENUE].options[0], id="x")  # same value, another id
        options[REVENUE] = replace(options[REVENUE], options=options[REVENUE].options + (same,))
        out = apply_decisions(tree, results, {REVENUE: Decision("switch", "x", "r")}, options)
        self.assertEqual(out[REVENUE].status, Status.PICKED)
        self.assertEqual(out[REVENUE].value, 1000e6)
        self.assertIn("kept", out[REVENUE].reason)

    def test_a_switch_a_check_with_unswitched_picks_confirms_is_picked(self):
        tree, results, options = setup(full_tree())
        make_wrong(results, options, REVENUE, 990e6)
        right = option_with(options[REVENUE], 1000e6).id
        out = apply_decisions(tree, results, {REVENUE: Decision("switch", right, "top line")}, options)
        self.assertEqual(out[REVENUE].status, Status.PICKED)
        self.assertEqual(out[REVENUE].value, 1000e6)
        self.assertIn("switched", out[REVENUE].reason)
        self.assertIn("gross_profit", out[REVENUE].reason)

    def test_a_switch_that_breaks_the_maths_is_a_gap(self):
        tree, results, options = setup(full_tree())
        wrong = option_with(options[REVENUE], 990e6).id
        out = apply_decisions(tree, results, {REVENUE: Decision("switch", wrong, "r")}, options)
        self.assertEqual(out[REVENUE].status, Status.GAP_LOW_CONFIDENCE)
        self.assertIsNone(out[REVENUE].value)

    def test_a_switch_no_check_confirms_is_a_gap(self):
        tree, results, options = setup(make_tree({IS: [("Revenues", 1000), ("CostOfRevenue", 600)]}))
        other = option_with(options[REVENUE], 600e6).id
        out = apply_decisions(tree, results, {REVENUE: Decision("switch", other, "r")}, options)
        self.assertEqual(out[REVENUE].status, Status.GAP_LOW_CONFIDENCE)
        self.assertEqual(out[REVENUE].status.value, "gap: low confidence")

    def test_two_switches_that_only_confirm_each_other_are_both_gaps(self):
        tree, results, options = setup(full_tree())
        make_wrong(results, options, REVENUE, 990e6)
        make_wrong(results, options, COST, 400e6)
        decisions = {REVENUE: Decision("switch", option_with(options[REVENUE], 1000e6).id, "r"),
                     COST: Decision("switch", option_with(options[COST], 600e6).id, "r")}
        out = apply_decisions(tree, results, decisions, options)
        self.assertEqual(out[REVENUE].status, Status.GAP_LOW_CONFIDENCE)
        self.assertEqual(out[COST].status, Status.GAP_LOW_CONFIDENCE)

    def test_a_gap_decision_is_a_low_confidence_gap_and_others_are_untouched(self):
        tree, results, options = setup(full_tree())
        out = apply_decisions(tree, results, {REVENUE: Decision("gap", None, "unsure")}, options)
        self.assertEqual(out[REVENUE].status, Status.GAP_LOW_CONFIDENCE)
        self.assertIn("unsure", out[REVENUE].reason)
        self.assertEqual(out[COST], results[COST])


class DecideFilingTests(unittest.TestCase):
    def confidences(self, options, flagged):
        return {key: FLAG if key in flagged else CALM for key in options}

    def test_only_flagged_picks_reach_the_llm(self):
        tree, results, options = setup(full_tree())
        prompts = []

        def llm(model, prompt, **kwargs):
            prompts.append(prompt)
            return reply((REVENUE, options[REVENUE].ours_id))

        out = decide_filing(tree, results, options, self.confidences(options, {REVENUE}), llm=llm, model="m")
        self.assertEqual(len(prompts), 1)
        self.assertNotIn(question_id(*COST), prompts[0])
        self.assertEqual(out[REVENUE].status, Status.PICKED)

    def test_nothing_flagged_makes_no_call(self):
        tree, results, options = setup(full_tree())
        calls = []
        out = decide_filing(tree, results, options, self.confidences(options, set()),
                            llm=lambda *a, **k: calls.append(a), model="m")
        self.assertEqual(calls, [])
        self.assertEqual(out, results)

    def test_a_failed_llm_makes_every_flagged_pick_a_gap_and_leaves_the_rest(self):
        tree, results, options = setup(full_tree())

        def llm(model, prompt, **kwargs):
            raise RuntimeError("gateway down")

        out = decide_filing(tree, results, options, self.confidences(options, {REVENUE}), llm=llm, model="m")
        self.assertEqual(out[REVENUE].status, Status.GAP_LOW_CONFIDENCE)
        self.assertIn(DECISION_NOT_RUN, out[REVENUE].reason)
        self.assertEqual(out[COST], results[COST])


if __name__ == "__main__":
    unittest.main()
