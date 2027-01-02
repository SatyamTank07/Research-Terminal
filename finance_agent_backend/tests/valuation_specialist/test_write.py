"""The valuation write step: the commentary cites figures only as fact slots, screened and filled by code."""

import unittest

from app.agents.specialized.valuation_specialist.facts import valuation_facts
from app.agents.specialized.valuation_specialist.write import MIN_COMMENTARY_CHARS, write_valuation_summary
from tests.forecast_fixtures import make_aapl_audit, make_forecast_output
from tests.valuation_fixtures import make_market, make_valuation_output

BRIDGE = ("Valuation bridge: the base case gives an enterprise value of {enterprise_value}, with "
          "{terminal_value_share} from the terminal value, and {fair_value_per_share} per share. ")
HURDLE = "Hurdle rate: the cost of equity is {cost_of_equity} on a beta of {beta} and a risk-free rate of {risk_free_rate}. "
RANGE = "Range: the WACC x growth grid brackets the base case, so the value is sensitive to the discount rate."


def _debt_unknown():
    audit = make_aapl_audit()
    bs = audit.balance_sheet.model_copy(update={"total_debt": None, "net_debt": None, "net_cash_position": None,
                                                "unreadable_debt": ["long_term_debt"]})
    return make_valuation_output(financial_audit=audit.model_copy(update={"balance_sheet": bs}),
                                 forecast=make_forecast_output(), market=make_market())


class TestValuationFacts(unittest.TestCase):
    def test_the_base_case_offers_the_bridge_the_hurdle_rate_and_the_range(self):
        facts = valuation_facts(make_valuation_output())
        for fact_id in ("enterprise_value", "equity_value", "fair_value_per_share", "wacc", "beta",
                        "bear_fair_value", "bull_fair_value", "probability_weighted_fair_value", "share_price",
                        "upside", "market_implied_growth"):
            self.assertIn(fact_id, facts)

    def test_figures_carry_the_sources_the_report_cites_and_computed_ones_none(self):
        facts = valuation_facts(make_valuation_output())
        self.assertEqual(facts.get("share_price").source, ("market", "price"))
        self.assertEqual(facts.get("fair_value_per_share").source, ("statements", None))
        self.assertIsNone(facts.get("wacc").source)
        self.assertIsNone(facts.get("beta").source)  # adjusted or overridden here, not the provider's figure
        self.assertEqual(facts.get("beta_raw").source, ("market", "beta"))

    def test_enterprise_value_only_offers_no_equity_per_share_or_market_fact(self):
        v = _debt_unknown()
        self.assertIsNone(v.implied_fair_value_per_share)
        facts = valuation_facts(v)
        self.assertIn("enterprise_value", facts)
        for fact_id in ("equity_value", "fair_value_per_share", "dcf_net_debt", "dcf_net_cash", "bear_fair_value",
                        "share_price", "upside", "dcf_diluted_shares"):
            self.assertNotIn(fact_id, facts)


class TestWriteValuationSummary(unittest.TestCase):
    def setUp(self):
        self.v = make_valuation_output()

    def _write(self, reply):
        return write_valuation_summary(self.v, lambda prompt: reply)

    def test_slots_fill_and_the_slot_form_is_kept(self):
        out = self._write(BRIDGE + HURDLE + RANGE)
        self.assertEqual(out.source, "llm")
        self.assertIn(f"${self.v.implied_fair_value_per_share:.2f} per share", out.text)
        self.assertNotIn("{", out.text)
        self.assertEqual(out.slots, BRIDGE + HURDLE + RANGE)

    def test_a_typed_figure_drops_its_sentence(self):
        with self.assertNoLogs("finance_agent.agents.valuation_specialist", "WARNING"):
            out = self._write(BRIDGE + HURDLE + RANGE + " The stock is worth $250.00 per share.")
        self.assertEqual(out.source, "llm")
        self.assertNotIn("$250.00", out.text)

    def test_a_reply_too_short_after_the_screen_takes_the_template(self):
        typed = "The enterprise value is $3,100,000M and the fair value is $210.00 per share. " * 5
        self.assertGreaterEqual(len(typed), MIN_COMMENTARY_CHARS)
        out = self._write(typed + "Range: the grid brackets the base case.")
        self.assertEqual((out.source, out.slots), ("template", ""))
        self.assertTrue(out.text.startswith("Valuation bridge:"))
        self.assertEqual((out.counts.sentences, out.counts.removed), (6, 5))  # the model's text, not the template's

    def test_a_failed_call_takes_the_template(self):
        def fail(prompt):
            raise RuntimeError("timeout")

        out = write_valuation_summary(self.v, fail)
        self.assertEqual((out.source, out.slots, out.counts), ("template", "", None))


if __name__ == "__main__":
    unittest.main()
