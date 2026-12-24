"""valuation_parameters calculate: this turn's inputs on top of the remembered ones, range checks, company binding."""

import unittest

from app.agents.specialized.supervisor.modules.valuation_parameters import (
    DEFAULT_TERMINAL_GROWTH,
    SESSION_KEY,
    InputReading,
    Step,
    resolve_terminal_growth,
    resolve_valuation_parameters,
)

NINE = {"ticker": "AAPL", "wacc": 0.09}


def values(**given):
    return InputReading(values=given)


class TestRemembering(unittest.TestCase):
    def test_unbound_values_attach_to_the_next_ticker(self):
        pending = resolve_valuation_parameters(values(wacc=0.08), None, None).overrides
        self.assertEqual(pending, {"ticker": None, "wacc": 0.08})
        self.assertEqual(resolve_valuation_parameters(InputReading(), pending, "abc").overrides, {"ticker": "ABC", "wacc": 0.08})

    def test_same_ticker_carries_names_it_and_current_values_win(self):
        parameters = resolve_valuation_parameters(values(beta=1.4), {**NINE, "beta": 1.2}, "AAPL")
        self.assertEqual(parameters.overrides, {**NINE, "beta": 1.4})
        self.assertEqual(parameters.carry_note, "Applied wacc specified earlier in the conversation.")
        self.assertIsNone(resolve_valuation_parameters(values(wacc=0.08), NINE, "AAPL").carry_note)

    def test_switching_company_drops_remembered_values(self):
        self.assertEqual(resolve_valuation_parameters(InputReading(), NINE, "TSLA").overrides, {})
        self.assertEqual(resolve_valuation_parameters(values(beta=0.9), NINE, "TSLA").overrides, {"ticker": "TSLA", "beta": 0.9})

    def test_the_session_key_and_the_house_growth(self):
        self.assertEqual(SESSION_KEY, "valuation_overrides")
        self.assertEqual((resolve_terminal_growth({"terminal_growth": 0.03}), resolve_terminal_growth({})), (0.03, 0.025))
        self.assertEqual(DEFAULT_TERMINAL_GROWTH, 0.025)


class TestClearsAndSteps(unittest.TestCase):
    def test_one_input_is_cleared_and_the_others_stay(self):
        kept = resolve_valuation_parameters(InputReading(cleared=frozenset({"beta"})), {**NINE, "beta": 1.4}, "AAPL")
        self.assertEqual(kept.overrides, NINE)

    def test_a_kept_value_of_another_company_is_asked_for(self):
        keep = InputReading(kept=frozenset({"wacc"}))
        self.assertEqual(resolve_valuation_parameters(keep, NINE, "AAPL").overrides, NINE)
        self.assertEqual(resolve_valuation_parameters(keep, NINE, "TSLA").unread, ("wacc",))
        self.assertEqual(resolve_valuation_parameters(keep, None, "AAPL").unread, ())  # nothing of the user's to keep

    def test_a_clear_goes_before_a_new_value(self):
        reading = InputReading(values={"wacc": 0.08}, cleared=frozenset({"wacc", "beta"}))
        self.assertEqual(resolve_valuation_parameters(reading, {**NINE, "beta": 1.4}, "AAPL").overrides, {**NINE, "wacc": 0.08})

    def test_a_step_moves_the_users_own_earlier_value(self):
        def step(name, amount, stored, relative=False):
            return resolve_valuation_parameters(InputReading(steps={name: Step(amount, relative)}), stored, "AAPL")

        self.assertEqual(step("wacc", 0.01, NINE).overrides, {"ticker": "AAPL", "wacc": 0.1})
        self.assertEqual(step("share_price", -0.2, {"ticker": "AAPL", "share_price": 200}, True).overrides["share_price"], 160)
        for stored in (None, {"ticker": "TSLA", "wacc": 0.09}, {"ticker": "AAPL", "beta": 1.1}):
            self.assertEqual(step("wacc", 0.01, stored).unread, ("wacc",))


class TestRangeChecks(unittest.TestCase):
    def test_implausible_values_are_refused_with_a_warning(self):
        refused = resolve_valuation_parameters(values(wacc=0.45, terminal_growth=0.09, beta=12), None, "AAPL")
        self.assertEqual((refused.overrides, len(refused.notes)), ({}, 3))
        self.assertEqual(refused.notes[0], "Ignored discount rate 45.00%: outside the plausible range 3.00%–25.00%; "
                                           "the model default was used.")

    def test_a_refused_value_leaves_the_earlier_one_and_says_so(self):
        refused = resolve_valuation_parameters(values(wacc=0.45), NINE, "AAPL")
        self.assertEqual(refused.overrides, NINE)
        self.assertTrue(refused.notes[0].endswith("your earlier 9.00% stays."))
        stepped = resolve_valuation_parameters(InputReading(steps={"share_price": Step(-300)}),
                                               {"ticker": "AAPL", "share_price": 200}, "AAPL")
        self.assertEqual(stepped.overrides["share_price"], 200)
        self.assertIn("Ignored share price $-100.00: it must be above zero", stepped.notes[0])

    def test_growth_must_stay_below_the_discount_rate_also_against_a_remembered_one(self):
        for reading, stored in (
            (values(wacc=0.04, terminal_growth=0.045), None),
            (values(terminal_growth=0.045), {"ticker": "AAPL", "wacc": 0.04}),
            (values(wacc=0.04), {"ticker": "AAPL", "terminal_growth": 0.045}),
        ):
            parameters = resolve_valuation_parameters(reading, stored, "AAPL")
            self.assertEqual(parameters.overrides, {"ticker": "AAPL", "wacc": 0.04})
            self.assertIn("Ignored terminal growth 4.50%: it must be below the 4.00% discount rate", parameters.notes[0])

    def test_a_value_that_could_not_be_read_is_handed_on_and_changes_nothing(self):
        parameters = resolve_valuation_parameters(InputReading(unread=("wacc",)), NINE, "AAPL")
        self.assertEqual((parameters.unread, parameters.overrides), (("wacc",), NINE))


if __name__ == "__main__":
    unittest.main()
