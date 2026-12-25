"""Words about figures the audit does not have: what is removed, and the sentence code writes instead."""

import json
import unittest

from app.agents.shared.facts import FactList
from app.agents.specialized.financial_auditor.context.audit_inputs import UncountedSecurities
from app.agents.specialized.financial_auditor.context.extract import NO_ROW, ExtractionResult
from app.agents.specialized.financial_auditor.modules.balance_sheet_strength import BalanceSheetResult
from app.agents.specialized.financial_auditor.unread import (
    drop_sentences,
    misstates_the_audit,
    name_unread,
    speaks_of_the_unknown,
    unknown_lines,
)
from app.agents.specialized.financial_auditor.write import render_write_prompt, write_auditor_summary

YEAR = 2031


def facts_without(*unread):
    """A small fact list of FY2031 with one figure of each line, less the `unread` ones, and FY2030's free cash flow."""
    facts = FactList()
    for line, label in (("revenue", "Revenue"), ("gross_margin", "Gross margin"), ("operating_expenses", "Operating expenses"),
                        ("operating_income", "Operating income"), ("net_income", "Net income"),
                        ("operating_cash_flow", "Operating cash flow"), ("capex", "Capital expenditures"),
                        ("free_cash_flow", "Free cash flow"), ("fcf_dollar_change", "Free cash flow change in dollars"),
                        ("dso", "Days sales outstanding (days)"), ("liquid_cash", "Liquid cash"), ("total_debt", "Total debt"),
                        ("net_cash", "Net cash (liquid cash minus total debt)"), ("current_ratio", "Current ratio"),
                        ("stockholders_equity", "Stockholders' equity"), ("roic", "ROIC"), ("roe", "ROE"),
                        ("diluted_shares", "Weighted diluted shares")):
        if line not in unread:
            facts.add_period(line, label, YEAR, 10.0, "usd_m")
    facts.add_period("free_cash_flow", "Free cash flow", YEAR - 1, 9.0, "usd_m")
    facts.add("one_off_1_FY2031", "One-off: impairment (depressed reported operating income), FY2031", 5.0, "usd_m", YEAR)
    return facts


class TestSpeaksOfTheUnknown(unittest.TestCase):
    def refused(self, sentence, *unread):
        facts = facts_without(*unread)
        return speaks_of_the_unknown(sentence, facts, unknown_lines(facts, YEAR))

    def test_a_sentence_that_blames_the_filer_is_refused_even_when_every_line_is_known(self):
        for sentence in ("Operating expenses grew at a rate that was not disclosed.", "Total debt figures weren't provided.",
                         "Working-capital days were not separately reported.", "The current ratio is unavailable.",
                         "The company did not disclose its share count."):
            self.assertTrue(self.refused(sentence), sentence)
        for sentence in ("Revenue was {revenue_FY2031}.", "The company reported no debt.", "This is not a concern."):
            self.assertFalse(self.refused(sentence), sentence)

    def test_an_unknown_line_may_not_be_spoken_of(self):
        cause = "The increase in free cash flow was driven by capital expenditures of {capex_FY2031}."
        self.assertTrue(self.refused(cause, "free_cash_flow", "fcf_dollar_change"))
        self.assertFalse(self.refused(cause))
        self.assertTrue(self.refused("Normalized operating income added back {one_off_1_FY2031}.", "operating_income"))
        self.assertTrue(self.refused("The net debt position is comfortable.", "net_cash"))

    def test_another_years_figure_of_the_line_may_be_cited(self):
        self.assertFalse(self.refused("Free cash flow was {free_cash_flow_FY2030} the year before.", "free_cash_flow"))

    def test_words_that_only_look_like_the_line_pass(self):
        self.assertFalse(self.refused("Non-operating income was small.", "operating_income"))
        self.assertFalse(self.refused("Net cash provided by operations was {operating_cash_flow_FY2031}.", "net_cash"))


    def test_debt_may_not_be_spoken_of_in_other_words_either(self):
        for sentence in ("The company carries no debt.", "It is debt-free.", "Borrowings remain modest.", "Leverage is low.",
                         "Its debt load is heavy.", "Long-term debt fell."):
            self.assertTrue(self.refused(sentence, "total_debt"), sentence)
            self.assertFalse(self.refused(sentence), sentence)
        for sentence in ("Operating leverage helped margins.", "It can leverage its scale."):
            self.assertFalse(self.refused(sentence, "total_debt"), sentence)

    def test_harmless_words_are_not_blame(self):
        for sentence in ("The audit raised no data quality findings.", "This does not present a going-concern risk.",
                         "Restricted cash is not available for general use."):
            self.assertFalse(self.refused(sentence), sentence)

    def test_cash_from_operations_and_capital_spending(self):
        self.assertFalse(self.refused("Net cash from operations covered dividends.", "net_cash"))
        self.assertTrue(self.refused("Capital spending rose sharply.", "capex"))

    def test_a_ratio_that_means_nothing_is_not_an_unread_one(self):
        def names(*unread):
            return [line.name for line in unknown_lines(facts_without(*unread), YEAR)]
        self.assertEqual(names("roe", "roic"), [])
        self.assertEqual(names("roe", "net_income"), ["net income", "ROE"])


class TestMisstatesTheAudit(unittest.TestCase):
    """The screen of the report's own prose, which speaks of more than the statements."""

    def refused(self, sentence, *unread):
        facts = facts_without(*unread)
        return misstates_the_audit(sentence, facts, unknown_lines(facts, YEAR))

    def test_a_claim_about_an_unknown_line_or_blame_for_a_line_is_refused(self):
        self.assertTrue(self.refused("The balance sheet carries no debt.", "total_debt"))
        self.assertTrue(self.refused("The company did not disclose its net income."))
        self.assertTrue(self.refused("Guidance was not provided, but leverage is low.", "total_debt"))

    def test_what_is_true_stays(self):
        self.assertFalse(self.refused("Net debt is unknown, so no fair value is stated.", "net_cash"))
        self.assertFalse(self.refused("Net debt could not be read.", "net_cash"))
        self.assertFalse(self.refused("The unknown share count prevents a per-share value.", "diluted_shares"))
        self.assertFalse(self.refused("The lack of confirmed operating income limits the forecast.", "operating_income"))
        self.assertFalse(self.refused("Projected unlevered free cash flow grows steadily.", "free_cash_flow"))
        self.assertFalse(self.refused("Management guidance was not provided."))


class TestDropSentences(unittest.TestCase):
    def test_the_label_stays_with_what_is_left_of_its_paragraph(self):
        text = "**One** Bad thing. Good thing.\n\n**Two** Bad thing.\n\n**Three** Good thing."
        self.assertEqual(drop_sentences(text, lambda s: "Bad" in s), ("**One** Good thing.\n\n**Three** Good thing.", 2))


class TestSummary(unittest.TestCase):
    def test_a_repair_cannot_bring_a_refused_sentence_back_and_it_is_counted(self):
        facts = facts_without("free_cash_flow")
        reply = json.dumps({"auditor_summary": "**Cash** Capex was {capex_FY2031}. Free cash flow was not disclosed. "
                                               "Net income was $10M."})
        rewrite = json.dumps({"rewrites": ["Free cash flow was strong beside net income of {net_income_FY2031}."]})
        result = write_auditor_summary("prompt", facts, lambda p: reply, lambda p: rewrite, unknown_lines(facts, YEAR))
        self.assertEqual(result.text, "**Cash** Capex was $10.0M.")
        self.assertEqual((result.counts.sentences, result.counts.baseless_claims), (3, 1))

    def prompt(self, facts):
        return render_write_prompt(ticker="TEST", fiscal_year=YEAR, audit={}, facts=facts, reconciliation_log=[],
                                   restatement_notes=[])

    def test_the_prompt_names_what_to_leave_out_and_asks_for_no_cause_of_an_unknown_change(self):
        prompt = self.prompt(facts_without("free_cash_flow", "fcf_dollar_change"))
        self.assertIn("We have no FY2031 figure for: free cash flow.", prompt)
        self.assertNotIn("if a capex cut explains", prompt)
        whole = self.prompt(facts_without())
        self.assertNotIn("[NOT READ]", whole)
        self.assertIn("if a capex cut explains", whole)


class TestNameUnread(unittest.TestCase):
    def extraction(self, **statuses):
        result = ExtractionResult(fiscal_year=YEAR, extractor="tagged")
        for name, status in statuses.items():
            prefix = "balance_sheet." if name in ("short_term_debt", "long_term_debt", "marketable_securities",
                                                  "current_assets") else ""
            result.missing_fields.append(f"FY{YEAR}.{prefix}{name}")
            if status:
                result.field_provenance[f"FY{YEAR}.{name}"] = {"status": status}
        return result

    def test_each_unread_line_is_named_with_its_years(self):
        result = self.extraction(operating_cash_flow="gap: ambiguous", net_income=None, short_term_debt=NO_ROW)
        result.missing_fields.append(f"FY{YEAR - 1}.operating_cash_flow")
        self.assertIn("operating cash flow (FY2030, FY2031), net income (FY2031) and short term debt (FY2031).",
                      name_unread(result, BalanceSheetResult(fiscal_year=YEAR, share_count_source="unknown")))

    def test_a_line_the_filing_does_not_print_is_not_named(self):
        self.assertIsNone(name_unread(self.extraction(gross_profit="not reported", current_assets=None),
                                      BalanceSheetResult(fiscal_year=YEAR, share_count_source="unknown")))

    def test_a_figure_known_in_part_says_so(self):
        result = self.extraction(short_term_debt="gap: ambiguous", long_term_debt="gap: ambiguous",
                                 marketable_securities="gap: ambiguous")
        said = name_unread(result, BalanceSheetResult(
            fiscal_year=YEAR, share_count_source="unknown", total_debt=100.0, total_liquid_cash=60.0,
            unread_noncontrolling_interests=True,
            uncounted_securities=[UncountedSecurities(label="Other investments", amount=80.0)]))
        self.assertEqual(said.count("the split of total debt into short and long term"), 1)
        self.assertIn("leave out investments not read as marketable: Other investments. Noncontrolling interests could not", said)


if __name__ == "__main__":
    unittest.main()
