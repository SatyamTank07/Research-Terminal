"""valuation_parameters verify: the judge names the input, but its number must stand in the user's message."""

import unittest

from app.agents.specialized.supervisor.modules.query_intent import InputChange
from app.agents.specialized.supervisor.modules.valuation_parameters import (
    SOME_INPUT,
    Step,
    changes_in_answer,
    input_question,
    read_input_changes,
)


def read(message, *changes, sets=True):
    """`changes`: (input, action, number as the judge copied it)."""
    return read_input_changes([InputChange(input=i, action=a, number=n) for i, a, n in changes], message, sets)


class TestValues(unittest.TestCase):
    def _value(self, message, name, number):
        reading = read(message, (name, "set", number))
        return reading.values.get(name)

    def test_a_rate_in_every_ordinary_form(self):
        for message, number, expected in (
            ("Calculate DCF with 9% WACC", "9%", 0.09), ("use 9 percent as the discount rate", "9 percent", 0.09),
            ("discount rate of 8.5", "8.5", 0.085), ("WACC 0.1", "0.1", 0.10), ("hurdle rate is 11", "11", 0.11),
            ("set it to nine percent", "nine percent", 0.09), ("eight and a half percent", "eight and a half percent", 0.085),
            ("nine point five percent please", "9.5%", 0.095), ("twenty-one percent", "21%", 0.21),
            ("a WACC of 850 bps", "850 bps", 0.085), ("WACC of 9%", "0.09", 0.09), ("WACC of 0.09", "9%", 0.09),
        ):
            with self.subTest(message):
                self.assertAlmostEqual(self._value(message, "wacc", number), expected)
        self.assertAlmostEqual(self._value("terminal growth of 1", "terminal_growth", "1"), 0.01)
        self.assertAlmostEqual(self._value("terminal growth of -1%", "terminal_growth", "-1%"), -0.01)

    def test_beta_and_price(self):
        self.assertAlmostEqual(self._value("use 1.3 for beta", "beta", "1.3"), 1.3)
        self.assertAlmostEqual(self._value("the shares cost $1,250.50", "share_price", "$1,250.50"), 1250.5)
        self.assertAlmostEqual(self._value("price $2024", "share_price", "$2024"), 2024.0)

    def test_a_number_that_is_not_in_the_message_is_not_used(self):
        for message, name, number in (
            ("use a lower WACC", "wacc", "8%"), ("use a WACC of 9%", "wacc", "8%"), ("WACC of 19%", "wacc", "9%"),
            ("use a higher WACC", "wacc", None), ("use a WACC of 8 to 9%", "wacc", "8 to 9%"),
        ):
            with self.subTest(message):
                reading = read(message, (name, "set", number))
                self.assertEqual((reading.values, reading.unread), ({}, (name,)))

    def test_a_number_of_the_wrong_kind_is_not_used(self):
        for message, name, number in (
            ("the price 5 years out", "share_price", "5"), ("price 2024 close", "share_price", "2024"),
            ("beta of 130%", "beta", "130%"), ("WACC of $9", "wacc", "$9"), ("an exit at 12x", "share_price", "12"),
        ):
            with self.subTest(message):
                self.assertEqual(read(message, (name, "set", number)).unread, (name,))

    def test_two_values_for_one_input_are_not_guessed_between(self):
        reading = read("WACC is 9% now, make it 8%", ("wacc", "set", "9%"), ("wacc", "set", "8%"))
        self.assertEqual((reading.values, reading.unread), ({}, ("wacc",)))
        mixed = read("set it to 9% and raise by 1 point", ("wacc", "raise", "1 point"), ("wacc", "set", "9%"))
        self.assertEqual((mixed.values, mixed.steps, mixed.unread), ({}, {}, ("wacc",)))


class TestStepsAndClears(unittest.TestCase):
    def test_a_rate_moves_by_points(self):
        for message, number, expected in (
            ("raise the WACC by 1 point", "1 point", 0.01), ("up by 50 bps", "50 bps", 0.005), ("add a point", "a point", 0.01),
            ("half a point more", "half a point", 0.005), ("0.5 higher", "0.5", 0.005), ("0.01 higher", "0.01", 0.01),
        ):
            with self.subTest(message):
                self.assertAlmostEqual(read(message, ("wacc", "raise", number)).steps["wacc"].amount, expected)

    def test_a_step_that_may_be_a_share_of_the_rate_is_not_read(self):
        self.assertEqual(read("raise the WACC by 10%", ("wacc", "raise", "10%")).unread, ("wacc",))

    def test_beta_and_price_move_by_an_amount_or_a_share(self):
        self.assertEqual(read("beta 0.2 lower", ("beta", "lower", "0.2")).steps, {"beta": Step(-0.2)})
        self.assertEqual(read("price 20% lower", ("share_price", "lower", "20%")).steps, {"share_price": Step(-0.2, True)})

    def test_one_input_or_all_can_be_cleared(self):
        self.assertEqual(read("drop the beta", ("beta", "clear", None)).cleared, {"beta"})
        self.assertEqual(len(read("reset", ("all", "clear", None)).cleared), 4)

    def test_an_input_the_judge_saw_but_did_not_name_is_unread(self):
        self.assertEqual(read("use my number").unread, (SOME_INPUT,))
        self.assertEqual(read("make it all 9%", ("all", "set", "9%")).unread, (SOME_INPUT,))
        self.assertEqual(read("Analyze Apple", sets=False).unread, ())


class TestAnswers(unittest.TestCase):
    """The reply to "What WACC should I use?"."""

    def _answer(self, message, *changes, asked=("wacc",)):
        found = changes_in_answer(asked, [InputChange(input=i, action=a, number=n) for i, a, n in changes], message)
        reading = read_input_changes(found, message, True) if found else None
        return reading and (dict(reading.values) or dict(reading.steps) or reading.unread or reading.cleared)

    def test_a_bare_number_is_the_new_value_whatever_the_judge_made_of_it(self):
        for message in ("10%", "10", "use 10%", "let's say ten percent", "make it 10 percent please"):
            for changes in ((), (("wacc", "raise", "10%"),), (("wacc", "set", None),)):
                with self.subTest(message, changes=changes):
                    self.assertEqual(self._answer(message, *changes), {"wacc": 0.10})
        self.assertEqual(self._answer("nine point five percent"), {"wacc": 0.095})

    def test_an_amount_of_change_and_another_input_are_left_to_the_judge(self):
        self.assertEqual(self._answer("1 point higher", ("wacc", "raise", "1 point")), {"wacc": Step(0.01)})
        self.assertEqual(self._answer("beta 1.2", ("beta", "set", "1.2")), {"beta": 1.2})
        self.assertEqual(self._answer("just use yours", ("wacc", "clear", None)), {"wacc"})
        self.assertIsNone(self._answer("10%", asked=("wacc", "beta")))

    def test_the_question_names_the_input_and_its_range(self):
        self.assertEqual(input_question(("wacc",)), "What WACC should I use? Please give a number (between 3% and 25%). "
                                                    "I have not run anything yet.")
        self.assertIn("What WACC and beta should I use?", input_question(("wacc", "beta")))
        self.assertIn("Which valuation input should I change", input_question((SOME_INPUT,)))

    def test_something_else_is_not_an_answer(self):
        for message in ("what does 10% mean?", "show me the risks", "never mind", "10% of revenue"):
            self.assertIsNone(self._answer(message), message)


if __name__ == "__main__":
    unittest.main()
