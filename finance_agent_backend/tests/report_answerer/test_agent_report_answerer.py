"""Chat answers from a saved report: checked figures, ratings and quotes only, and a plain "not in the report"."""

import json
import unittest
from datetime import date
from unittest.mock import patch

from app.agents.shared.citations import SourceChunk
from app.agents.shared.facts import format_fact
from app.agents.specialized.financial_auditor.context.audit_inputs import UncountedSecurities
from app.agents.specialized.report_answerer import ReportAnswererAgent, ReportRecord
from app.agents.specialized.report_answerer.context import build_context, likely_figures
from tests.forecast_fixtures import make_aapl_audit
from tests.lead_synthesizer.report_fixtures import (
    audit_with_provenance,
    mock_dcf,
    mock_forecast,
    mock_risk,
    moat_with_evidence,
)
from tests.valuation_fixtures import make_valuation_output

RESOLVER = "app.agents.shared.citations.resolve_chunk_metadata"


def _record(**changes) -> ReportRecord:
    fields = dict(
        ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025, report_date=date(2026, 12, 22),
        outputs={"business_moat": moat_with_evidence(), "financial_audit": audit_with_provenance(),
                 "forecast": mock_forecast(), "dcf_valuation": mock_dcf(), "risk_audit": mock_risk()},
        prose_slots={"bottom_line": "The stance rests on {wacc}."},
    )
    return ReportRecord(**{**fields, **changes})


def _chunks(ids):
    return {i: SourceChunk(chunk_id=i, document_id="doc", chunk_index=0, ticker="AAPL", fiscal_year=2025) for i in ids}


class AnswerCase(unittest.TestCase):
    def ask(self, *replies, question="How did it do?", record=None, messages=None):
        """Runs one question; `replies` are the model's replies in order (a dict, raw text or an exception)."""
        self.prompts = []
        queue = list(replies)

        def fake_llm(agent, prompt, system_prompt, callbacks):
            self.prompts.append(prompt)
            reply = queue.pop(0) if queue else "{}"
            if isinstance(reply, Exception):
                raise reply
            return reply if isinstance(reply, str) else json.dumps(reply)

        with patch.object(ReportAnswererAgent, "_run_answer_llm", fake_llm), patch(RESOLVER, side_effect=_chunks):
            return ReportAnswererAgent().answer(question, record or _record(), messages=messages)


class TestAnswered(AnswerCase):
    def test_a_figure_is_filled_and_cites_its_own_row_and_year(self):
        reply = self.ask({"answer": "Revenue was {revenue_FY2025} against {revenue_FY2024}.", "missing": ""})
        self.assertEqual(reply.status, "answered")
        self.assertTrue(reply.content.startswith("Revenue was $416.2B[[1]](#cite-1) against $391.0B"))
        self.assertEqual(reply.sources[0].derived_from, "Computed from the audited income statement")
        self.assertEqual([c.chunk_id for c in reply.sources[0].chunks], ["income_statement-fy2025"])

    def test_the_answer_says_which_report_it_comes_from(self):
        reply = self.ask({"answer": "Revenue was {revenue_FY2025}."})
        self.assertTrue(reply.content.endswith("_From the Apple Inc. FY2025 report of 22 December 2026._"))

    def test_the_year_is_named_by_the_day_it_ended(self):
        record = _record(year_end=date(2025, 9, 27))
        said = "FY2025 is the year ended 27 September 2025."
        self.assertIn(said, self.ask({"answer": "Revenue was {revenue_FY2025}."}, record=record).content)
        self.assertIn(said, self.ask({"answer": "", "missing": "CEO pay"}, record=record).content)

    def test_a_price_dependent_answer_dates_the_price(self):
        for answer in ("Fair value is {fair_value_per_share}.", "The stock looks {valuation_stance}."):
            self.assertIn("Share price and fair value are as of the report date.", self.ask({"answer": answer}).content)

    def test_a_quote_slot_becomes_the_marker_of_that_quote(self):
        reply = self.ask({"answer": "Android makers compete hard {quote_moat_2}."})
        self.assertTrue(reply.content.startswith("Android makers compete hard[[1]](#cite-1)."))
        self.assertEqual((reply.sources[0].kind, reply.sources[0].quote),
                         ("verbatim", "The Company faces substantial competition from Android OEMs"))

    def test_no_verified_moat_is_an_answer(self):
        moat = moat_with_evidence().model_copy(update={"economic_moat_type": "None", "moat_assessment": "no_moat"})
        reply = self.ask({"answer": "The report found {moat_type}: {moat_evidence}."},
                         record=_record(outputs={"business_moat": moat}))
        self.assertEqual(reply.status, "answered")
        self.assertTrue(reply.content.startswith("The report found no moat: no moat was found."))

    def test_unknown_net_debt_is_an_answer(self):
        audit = audit_with_provenance()
        balance = audit.balance_sheet
        balance.total_debt, balance.net_debt, balance.unreadable_debt = None, None, ["short_term_debt"]
        reply = self.ask({"answer": "Net debt is {net_debt_status}."}, record=_record(outputs={"financial_audit": audit}))
        self.assertTrue(reply.content.startswith("Net debt is unknown (short-term-debt could not be read or confirmed)."))

    def test_unknown_cash_is_named_as_the_reason_net_debt_is_unknown(self):
        audit = audit_with_provenance()
        audit.balance_sheet.net_debt, audit.balance_sheet.cash_and_equivalents = None, None
        reply = self.ask({"answer": "Net debt is {net_debt_status}."}, record=_record(outputs={"financial_audit": audit}))
        self.assertTrue(reply.content.startswith("Net debt is unknown (cash-and-equivalents could not be read or confirmed)."))

    def test_investments_left_out_of_net_debt_and_unread_minority_interests_are_answers(self):
        audit = audit_with_provenance()
        balance = audit.balance_sheet
        balance.uncounted_securities = [UncountedSecurities(label="Other investments", amount=80.0, at_least=True)]
        balance.unread_noncontrolling_interests = True
        answer = "Left out: {securities_not_counted}. Noncontrolling interests: {noncontrolling_interests_status}."
        reply = self.ask({"answer": answer}, record=_record(outputs={"financial_audit": audit}))
        self.assertIn("Left out: Other investments (at least $80.0M).", reply.content)
        self.assertIn("not read or confirmed, so not subtracted", reply.content)

    def test_a_missing_fair_value_is_answered_with_its_reason(self):
        audit = make_aapl_audit()
        audit.balance_sheet.valuation_shares_outstanding = None
        outputs = {"dcf_valuation": make_valuation_output(financial_audit=audit)}
        reply = self.ask({"answer": "The fair value per share is {fair_value_status}."}, record=_record(outputs=outputs))
        self.assertTrue(reply.content.startswith("The fair value per share is not stated (share count unknown)."))

    def test_a_partly_answered_question_names_what_is_missing(self):
        reply = self.ask({"answer": "Revenue was {revenue_FY2025}.", "missing": "the CEO's pay"})
        self.assertIn("Not in the report: the CEO's pay.", reply.content)

    def test_an_answer_survives_when_its_sources_cannot_be_resolved(self):
        with patch("app.agents.shared.citations.CitationRegistry.finalize", side_effect=RuntimeError("db down")), \
                self.assertLogs("finance_agent.agents.report_answerer", "ERROR"):
            reply = self.ask({"answer": "Revenue was {revenue_FY2025}."})
        self.assertIn("Revenue was $416.2B.", reply.content)
        self.assertIn("could not be attached", reply.content)
        self.assertEqual(reply.sources, [])


class TestScreened(AnswerCase):
    def test_a_typed_figure_is_rewritten_with_its_slot_by_one_repair_call(self):
        reply = self.ask({"answer": "Revenue was $416.2B."}, {"rewrites": ["Revenue was {revenue_FY2025}."]})
        self.assertTrue(reply.content.startswith("Revenue was $416.2B[[1]]"))
        self.assertNotIn("left out", reply.content)
        self.assertEqual(len(self.prompts), 2)

    def test_a_figure_the_repair_cannot_fix_drops_its_sentence_only(self):
        reply = self.ask({"answer": "Revenue was {revenue_FY2025}. Apple sold 230 million iPhones."},
                         {"rewrites": ["It sold 230 million of them."]})
        self.assertEqual(reply.status, "answered")
        self.assertNotIn("230", reply.content)
        self.assertIn("One statement could not be checked against the report and was left out.", reply.content)
        self.assertEqual(len(self.prompts), 2)

    def test_an_answer_from_the_models_memory_is_refused(self):
        reply = self.ask({"answer": "Apple's best-selling product is the iPhone.", "missing": ""})
        self.assertEqual((reply.status, reply.sources), ("not_in_report", []))
        self.assertNotIn("iPhone", reply.content)
        self.assertIn("could not back an answer", reply.content)

    def test_a_sentence_resting_on_nothing_is_dropped_beside_a_supported_one(self):
        reply = self.ask({"answer": "Revenue was {revenue_FY2025}. Everyone loves the brand."}, {"rewrites": [""]})
        self.assertNotIn("Everyone", reply.content)
        self.assertEqual(reply.status, "answered")

    def test_a_typed_rating_gets_its_slot_from_the_repair(self):
        reply = self.ask({"answer": "The overall risk is severe."}, {"rewrites": ["The overall risk is {risk_profile}."]})
        self.assertEqual(reply.status, "answered")
        self.assertIn("The overall risk is High.", reply.content)

    def test_a_listed_slot_replaces_its_typed_value(self):
        shown = format_fact(build_context(_record()).figures.get("free_cash_flow_FY2024"))
        reply = self.ask({"slots": ["free_cash_flow_FY2024"], "answer": f"Free cash flow was {shown}."})
        self.assertEqual((reply.status, len(self.prompts)), ("answered", 1))
        self.assertIn(shown, reply.content)
        self.assertEqual(self.ask({"slots": [], "answer": f"Free cash flow was {shown}."}, {"rewrites": [""]}).status,
                         "not_in_report")

    def test_the_answerer_sees_what_the_audit_could_not_read(self):
        audit = make_aapl_audit().model_copy(update={"not_read": "**Not Read** We could not read net income (FY2025)."})
        self.assertIn("could not read net income", build_context(_record(outputs={"financial_audit": audit})).prose["not read"])
        self.assertNotIn("not read", build_context(_record(outputs={"financial_audit": make_aapl_audit()})).prose)

    def test_a_product_question_shows_the_lines_by_size(self):
        record = _record()
        likely = list(likely_figures("What is its best-selling product?", record, build_context(record).figures))
        self.assertEqual((likely[0].id, likely[0].subject), ("segment_americas_revenue_FY2025", "Americas"))

    def test_a_segment_figure_under_another_name_is_dropped(self):
        wrong = "The best seller is the iPhone, which made {segment_americas_revenue_FY2025}."
        self.assertEqual(self.ask({"answer": wrong}, {"rewrites": [wrong]}).status, "not_in_report")
        right = "The Americas made {segment_americas_revenue_FY2025}."
        self.assertEqual(self.ask({"answer": right}).status, "answered")

    def test_an_invented_quote_is_refused(self):
        reply = self.ask({"answer": 'The filing says "customers will never leave the ecosystem".'})
        self.assertEqual(reply.status, "not_in_report")

    def test_a_slot_for_an_agent_that_did_not_run_is_refused(self):
        reply = self.ask({"answer": "Fair value is {fair_value_per_share}."},
                         record=_record(outputs={"financial_audit": audit_with_provenance()}))
        self.assertEqual(reply.status, "not_in_report")


class TestNotInReportAndFailed(AnswerCase):
    def test_the_reply_names_what_is_missing_and_what_the_report_covers(self):
        reply = self.ask({"answer": "", "missing": "the CEO's pay"},
                         record=_record(outputs={"financial_audit": audit_with_provenance(), "risk_audit": mock_risk()}))
        self.assertEqual(reply.status, "not_in_report")
        self.assertEqual(reply.content, (
            "This is not in the Apple Inc. FY2025 report of 22 December 2026: the CEO's pay. That report covers the "
            "audited financial statements and the risk factors. I only looked in the report; the 10-K itself may say more."))

    def test_the_missing_phrase_cannot_carry_a_figure_or_a_long_claim(self):
        for missing in ("CEO pay of $74 million", "the best-selling product, which is widely known to be the iPhone by a very wide margin"):
            reply = self.ask({"answer": "", "missing": missing})
            self.assertEqual(reply.status, "not_in_report")
            self.assertNotIn(missing, reply.content)

    def test_a_failed_or_unreadable_call_never_gives_an_unchecked_answer(self):
        for bad in (RuntimeError("timeout"), "Revenue was $1.", {"reply": "Revenue was $1."}):
            reply = self.ask(bad)
            self.assertEqual((reply.status, reply.sources), ("failed", []))
            self.assertNotIn("$1", reply.content)


class TestWhatTheModelSees(AnswerCase):
    def test_slots_question_and_recent_turns_are_shown_and_the_report_tables_are_not(self):
        long_report = "Earlier report. " * 200
        messages = [{"role": "user", "content": "Analyze AAPL"}, {"role": "assistant", "content": long_report},
                    {"role": "user", "content": "And its debt?"}]
        self.ask({"answer": ""}, question="And its debt?", messages=messages)
        prompt = self.prompts[0]
        self.assertIn("{revenue_FY2025}: Revenue, FY2025 = $416.2B", prompt)
        self.assertIn("{segment_americas_revenue_FY2025}", prompt)
        self.assertIn("The stance rests on {wacc}.", prompt)
        self.assertIn("user: Analyze AAPL", prompt)
        self.assertTrue(prompt.endswith("QUESTION\nAnd its debt?"))
        self.assertLess(prompt.count("Earlier report."), 50)
        self.assertNotIn("| :---", prompt)

    def test_the_figure_asked_for_is_repeated_beside_the_question(self):
        record = _record()
        figures = build_context(record).figures
        for question, wanted in (("What was Apple Inc.'s free cash flow in FY2024?", "free_cash_flow_FY2024"),
                                 ("How did revenue change?", "revenue_change_FY2025"),
                                 ("Revenue of the Americas segment?", "segment_americas_revenue_FY2025")):
            likely = [fact.id for fact in likely_figures(question, record, figures)]
            self.assertIn(wanted, likely[:6], question)
            self.assertLessEqual(len(likely), 25)
        self.assertEqual(len(likely_figures("Who runs the company?", record, figures)), 0)

    def test_rating_and_quote_slots_sit_inside_the_risk_they_belong_to(self):
        self.ask({"answer": ""})
        risk_line = next(line for line in self.prompts[0].split("\n") if line.startswith("- R1."))
        self.assertIn("severity {risk_R1_severity}", risk_line)
        self.assertIn("{quote_risk_R1_1}", risk_line)

    def test_a_single_topic_report_offers_only_its_own_slots(self):
        context = build_context(_record(outputs={"risk_audit": mock_risk()}))
        self.assertEqual(len(context.figures), 0)
        self.assertIn("risk_profile", context.findings)
        self.assertTrue(len(context.quotes) > 0)


if __name__ == "__main__":
    unittest.main()
