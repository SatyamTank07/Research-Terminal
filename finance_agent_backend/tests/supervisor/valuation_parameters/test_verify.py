"""valuation_parameters verify: the model names the input, but its number must stand in the user's message."""

import unittest

from app.agents.specialized.supervisor.modules.valuation_parameters import (
    SOME_INPUT,
    InputChange,
    Step,
    bare_answer,
    input_question,
    is_short_reply,
    may_change_an_input,
    read_input_changes,
)


def read(message, *changes, sets=True, remembered=None):
    """`changes`: (input, action, number as the model copied it)."""
    return read_input_changes([InputChange(input=i, action=a, number=n) for i, a, n in changes], message, sets, remembered)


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

    def test_an_input_the_router_saw_but_did_not_name_is_unread(self):
        self.assertEqual(read("use my number").unread, (SOME_INPUT,))
        self.assertEqual(read("make it all 9%", ("all", "set", "9%")).unread, (SOME_INPUT,))
        self.assertEqual(read("Analyze Apple", sets=False).unread, ())


class TestKeeping(unittest.TestCase):
    NINE = {"ticker": "AAPL", "wacc": 0.09}

    def test_a_value_repeated_from_the_session_is_kept_not_asked_for(self):
        for change in (("wacc", "keep", None), ("wacc", "set", "9%"), ("wacc", "set", "0.09")):
            reading = read("drop the beta but keep my WACC", ("beta", "clear", None), change, remembered=self.NINE)
            self.assertEqual((reading.kept, reading.cleared, reading.unread, reading.values), ({"wacc"}, {"beta"}, (), {}), change)

    def test_another_number_that_is_not_in_the_message_is_still_asked_for(self):
        self.assertEqual(read("keep my WACC", ("wacc", "set", "8%"), remembered=self.NINE).unread, ("wacc",))
        self.assertEqual(read("keep my WACC", ("wacc", "set", "9%")).unread, ("wacc",))

    def test_keeping_what_was_never_set_is_a_misreading_and_asked_for(self):
        for remembered in (None, {"ticker": "AAPL", "beta": 1.4}):
            reading = read("Tesla with a 9% WACC", ("wacc", "keep", None), remembered=remembered)
            self.assertEqual((reading.kept, reading.unread), (frozenset(), (SOME_INPUT,)))
        both = read("WACC 10%, the rest stays", ("wacc", "set", "10%"), ("beta", "keep", None), remembered=self.NINE)
        self.assertEqual((both.values, both.unread), ({"wacc": 0.10}, ()))
        self.assertEqual(read("keep them all", ("all", "keep", None), remembered=self.NINE).kept, {"wacc"})

    def test_clearing_all_but_one_keeps_that_one(self):
        reading = read("reset all but the WACC", ("all", "clear", None), ("wacc", "keep", None), remembered=self.NINE)
        self.assertEqual((reading.kept, reading.cleared), ({"wacc"}, {"terminal_growth", "beta", "share_price"}))


class TestAnswers(unittest.TestCase):
    """The reply to "What WACC should I use?"."""

    def test_a_bare_number_is_the_new_value(self):
        for message in ("10%", "10", "use 10%", "let's say ten percent", "make it 10 percent please", "a 10% discount rate"):
            with self.subTest(message):
                self.assertEqual(read_input_changes(bare_answer(("wacc",), message), message, True).values, {"wacc": 0.10})

    def test_anything_else_is_left_to_the_model(self):
        for message in ("1 point higher", "beta 1.2", "just use yours", "10% of revenue", "what does 10% mean?", "10% or 11%"):
            self.assertEqual(bare_answer(("wacc",), message), [], message)
        self.assertEqual(bare_answer(("wacc", "beta"), "10%"), [])
        self.assertEqual(bare_answer((SOME_INPUT,), "10%"), [])

    def test_a_short_reply_and_a_message_worth_a_second_look(self):
        self.assertTrue(is_short_reply("just use yours"))
        self.assertFalse(is_short_reply("what is that?") or is_short_reply("give me a full report on Ford at 10%"))
        self.assertTrue(may_change_an_input("DCF on Tesla, WACC 9%") and may_change_an_input("value it with the stock trading at $180"))
        self.assertFalse(may_change_an_input("Analyze Apple for 2024") or may_change_an_input("Explain the WACC"))

    def test_the_question_names_the_input_and_its_range(self):
        self.assertEqual(input_question(("wacc",)), "What WACC should I use? Please give a number (between 3% and 25%). "
                                                    "I have not run anything yet.")
        self.assertIn("What WACC and beta should I use?", input_question(("wacc", "beta")))
        self.assertIn("Which valuation input should I change", input_question((SOME_INPUT,)))


if __name__ == "__main__":
    unittest.main()
