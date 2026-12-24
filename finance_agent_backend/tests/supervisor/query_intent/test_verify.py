"""query_intent verify: the judge's labels decide the path; a failed call is never guessed at."""

import unittest
from typing import get_args

from app.agents.pipeline import routes
from app.agents.pipeline.routes import ROUTES
from app.agents.specialized.supervisor.modules.query_intent import (
    CONVERSATIONAL,
    TOPIC_REPORT,
    QueryType,
    ReportType,
    SupervisorExtraction,
    prefer_named_report,
    resume_pending_request,
    verify_query_intent,
)


def _intent(names_company=False, **labels):
    intent = verify_query_intent(SupervisorExtraction(**labels), names_company)
    return intent.kind, intent.report_type, intent.sets_inputs


class TestVerifyQueryIntent(unittest.TestCase):
    def test_report_types_are_exactly_the_routes(self):
        self.assertEqual(set(get_args(ReportType)), set(ROUTES))
        self.assertEqual(set(get_args(QueryType)), set(ROUTES) | {CONVERSATIONAL})
        self.assertEqual(CONVERSATIONAL, routes.CONVERSATIONAL)

    def test_a_new_analysis_keeps_its_report_and_may_set_inputs(self):
        self.assertEqual(set(TOPIC_REPORT.values()), set(ROUTES))
        for topic, report_type in TOPIC_REPORT.items():
            self.assertEqual(_intent(kind="new_analysis", topic=topic), ("new_analysis", report_type, True))

    def test_a_new_analysis_without_a_topic_is_the_full_report(self):
        self.assertEqual(_intent(kind="new_analysis"), ("new_analysis", "full_10k_report", True))

    def test_a_company_question_may_have_no_covering_report_and_sets_nothing(self):
        self.assertEqual(_intent(kind="company_question"), ("company_question", None, False))

    def test_a_question_with_the_users_own_input_is_a_new_valuation(self):
        self.assertEqual(_intent(kind="company_question", sets_valuation_input=True),
                         ("new_analysis", "dcf_valuation_only", True))

    def test_a_bare_company_reply_resumes_the_report_asked_for_before(self):
        whole = verify_query_intent(SupervisorExtraction(kind="new_analysis", topic="whole_company"))
        for message, pending, expected in (
            ("Apple", "dcf_valuation_only", "dcf_valuation_only"),
            ("Apple", None, "full_10k_report"),
            ("full report Apple", "dcf_valuation_only", "full_10k_report"),
            ("tell me about Apple and its rivals", "dcf_valuation_only", "full_10k_report"),
            ("Microsoft, and use fiscal 2024", "dcf_valuation_only", "dcf_valuation_only"),
            ("Let's take Ford, on the 2023 10-K", "financial_audit_only", "financial_audit_only"),
            ("Forget the DCF, just analyze Pfizer", "dcf_valuation_only", "full_10k_report"),
            ("Never mind that, look at Pfizer", "dcf_valuation_only", "full_10k_report"),
            ("Skip the DCF and look at Pfizer", "dcf_valuation_only", "full_10k_report"),
            ("Microsoft, on fiscal 2024, and then compare the cloud unit too", "dcf_valuation_only", "full_10k_report"),
        ):
            self.assertEqual(resume_pending_request(whole, message, pending).report_type, expected, message)
        risks = verify_query_intent(SupervisorExtraction(kind="new_analysis", topic="risks"))
        self.assertEqual(resume_pending_request(risks, "Apple risks", "dcf_valuation_only"), risks)

    def test_a_longer_question_is_not_a_reply_to_ours(self):
        asked = verify_query_intent(SupervisorExtraction(kind="company_question", topic="whole_company"))
        self.assertEqual(resume_pending_request(asked, "Is Pfizer a good company?", "dcf_valuation_only"), asked)

    def test_the_one_report_a_message_names_beats_the_whole_company(self):
        whole = verify_query_intent(SupervisorExtraction(kind="new_analysis", topic="whole_company"))
        for message, expected in (
            ("Audit Tesla's 2023 10-K", "financial_audit_only"), ("DCF on the Visa 10-K", "dcf_valuation_only"),
            ("Ford 10-K, moat please", "business_moat_only"), ("Pull the risk factors from Visa's 10-K", "risk_factors_only"),
            ("Full report on Walmart, with the audit", "full_10k_report"), ("Audit Ford and run a DCF", "full_10k_report"),
            ("Analyze Ford and its moat", "full_10k_report"), ("Tesla, but skip the audit", "full_10k_report"),
            ("Look into Tesla", "full_10k_report"),
        ):
            self.assertEqual(prefer_named_report(whole, message).report_type, expected, message)

    def test_a_named_report_changes_neither_a_question_nor_another_topic(self):
        for labels in ({"kind": "company_question", "topic": "whole_company"}, {"kind": "new_analysis", "topic": "risks"}):
            intent = verify_query_intent(SupervisorExtraction(**labels))
            self.assertEqual(prefer_named_report(intent, "Audit Tesla's 10-K"), intent)

    def test_setting_an_input_without_a_topic_is_a_valuation(self):
        self.assertEqual(_intent(kind="new_analysis", sets_valuation_input=True)[1], "dcf_valuation_only")

    def test_general_questions_and_greetings_carry_no_report(self):
        for kind in ("general_question", "greeting_or_help"):
            self.assertEqual(_intent(kind=kind, topic="valuation"), (kind, None, False))

    def test_a_general_question_naming_a_company_is_a_company_question(self):
        self.assertEqual(_intent(True, kind="general_question", topic="business"),
                         ("company_question", "business_moat_only", False))

    def test_a_failed_or_unknown_judge_answer_is_unclear(self):
        unknown = SupervisorExtraction.model_construct(kind="price_target", topic="other")
        for extraction in (None, unknown):
            intent = verify_query_intent(extraction)
            self.assertEqual((intent.kind, intent.report_type, intent.provenance, intent.sets_inputs),
                             ("unclear", None, "deterministic_rule", False))


if __name__ == "__main__":
    unittest.main()
