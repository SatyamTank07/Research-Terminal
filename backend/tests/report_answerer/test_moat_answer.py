"""A question about a moat that was not verified: always answered, in code's words, never as "no moat" by the model."""

import unittest

from app.agents.specialized.report_answerer import ReportAnswererAgent
from app.agents.specialized.report_answerer.context import build_context
from app.agents.specialized.report_answerer.moat_answer import (
    READY_MADE,
    asks_about_a_moat,
    state_moat_status,
    without_the_moat,
)
from tests.lead_synthesizer.report_fixtures import moat_with_evidence
from tests.report_answerer.test_agent_report_answerer import AnswerCase, _record

SAID = {
    "unsupported": "The report says that a moat could not be confirmed, which does not mean there is none.",
    "not_assessed": "The report says that the moat was not assessed.",
    "no_moat": "The report says that the analysis found no moat.",
}
QUESTION = "Does it have a moat?"


def moat(status):
    if status == "verified":
        return moat_with_evidence().model_copy(update={"moat_assessment": "verified"})
    # as an older run stored it, with a reason that blames the filing
    return moat_with_evidence().model_copy(update={
        "moat_assessment": status, "economic_moat_type": "None", "moat_durability": "Indeterminate",
        "moat_rationale": "The filing does not support a moat."})


def record(status, **changes):
    outputs = {**_record().outputs, "business_moat": moat(status)}
    return _record(outputs=outputs, **changes)


class TestMoatAnswer(AnswerCase):
    def answer(self, status, *replies, question=QUESTION):
        return self.ask(*replies, question=question, record=record(status))

    def test_the_status_slot_becomes_the_ready_made_sentence_once(self):
        for status, said in SAID.items():
            for text in ("{moat_status}.", "No, the report finds {moat_status}.", f"{READY_MADE} {READY_MADE}"):
                with self.subTest(status=status, text=text):
                    reply = self.answer(status, {"answer": text, "missing": "the economic moat"})
                    self.assertEqual(reply.status, "answered")
                    self.assertTrue(reply.content.startswith(f"{said}\n\n_From the"), reply.content)

    def test_a_verdict_the_model_types_is_replaced_while_the_moat_is_open(self):
        for status in ("unsupported", "not_assessed"):
            for text in ("It has no moat.", "The company has strong network effects {quote_moat_2}.",
                         "It has no moat. Its competitive position is unproven."):
                with self.subTest(status=status, text=text):
                    self.assertTrue(self.answer(status, {"answer": text}).content.startswith(f"{SAID[status]}\n\n_From the"))

    def test_the_fact_beside_a_verdict_stays(self):
        reply = self.answer("unsupported", {"answer": "Revenue was {revenue_FY2025}, but it has no moat."}, question="How is it doing?")
        self.assertTrue(reply.content.startswith("Revenue was $416.2B[[1]](#cite-1). " + SAID["unsupported"]))

    def test_a_rewrite_is_screened_too(self):
        reply = self.answer("unsupported", {"answer": "Revenue was $416.2B."},
                            {"rewrites": ["Revenue was {revenue_FY2025}, but it lacks a competitive advantage."]})
        self.assertTrue(reply.content.startswith("Revenue was $416.2B[[1]](#cite-1). " + SAID["unsupported"]))

    def test_a_moat_question_is_answered_even_when_the_model_finds_nothing(self):
        for status, said in SAID.items():
            for replies in (({"answer": "", "missing": "the moat"},), ({"answer": "It is hard to say."}, {"rewrites": [""]})):
                with self.subTest(status=status, replies=replies):
                    reply = self.answer(status, *replies)
                    self.assertEqual((reply.status, reply.content.startswith(said)), ("answered", True))
                    self.assertNotIn("Not in the report", reply.content)

    def test_the_status_is_added_when_the_answer_to_a_moat_question_leaves_it_out(self):
        for status, said in SAID.items():
            for text in ("Revenue was {revenue_FY2025}.", "The company has no moat. Revenue was {revenue_FY2025}."):
                for question in (QUESTION, "What is its edge?", "What advantages does it have over competitors?"):
                    with self.subTest(status=status, text=text, question=question):
                        content = self.answer(status, {"answer": text}, {"rewrites": [""]}, question=question).content
                        self.assertTrue(content.startswith(f"{said} Revenue was $416.2B"), content)

    def test_the_status_is_never_the_whole_answer_to_another_question(self):
        for text in ("It has a weak moat, rated {risk_R1_severity}.", "- It has a weak moat.", "1. It has a weak moat."):
            reply = self.answer("unsupported", {"answer": text}, question="What is the biggest risk?")
            self.assertEqual(reply.status, "not_in_report", text)
        risk = "The biggest risk is losing its competitive advantage to new entrants, rated {risk_R1_severity}."
        reply = self.answer("unsupported", {"answer": risk}, question="What is the biggest risk?")
        self.assertTrue(reply.content.startswith("The biggest risk is losing its competitive advantage to new entrants, rated Severe."))

    def test_a_finding_of_no_moat_is_not_contradicted(self):
        for text in ("The analysis found a wide moat {quote_moat_2}.", "The filing does not support a moat {quote_moat_2}.",
                     "The company has a wide moat that is not easily copied {quote_moat_2}.",
                     "It has a durable competitive advantage, and no rival comes close {quote_moat_2}.",
                     "There is no doubt it has a strong moat {quote_moat_2}.", "High switching costs protect it {quote_moat_2}.",
                     "The disclosures do not support a moat {quote_moat_2}.", "The document provides no evidence of a moat {quote_moat_2}."):
            with self.subTest(text):
                self.assertTrue(self.answer("no_moat", {"answer": text}).content.startswith(f"{SAID['no_moat']}\n\n_From the"))

    def test_what_backs_a_finding_of_no_moat_stays(self):
        for text in ("It has no moat because Android makers compete hard {quote_moat_2}.", "It does not have a moat {quote_moat_2}.",
                     "Switching costs are low, so customers can leave {quote_moat_2}.", "It has low switching costs {quote_moat_2}.",
                     "The lack of strong network effects shows {quote_moat_2}."):
            with self.subTest(text):
                self.assertIn(text.split(" {")[0], self.answer("no_moat", {"answer": text}).content)
        reply = self.answer("no_moat", {"answer": "The biggest risk is low barriers to entry, rated {risk_R1_severity}."},
                            question="What is the biggest risk?")
        self.assertTrue(reply.content.startswith("The biggest risk is low barriers to entry, rated Severe."))

    def test_what_counts_as_a_question_about_a_moat(self):
        for question in ("What is Apple's edge?", "Does it have any advantages?", "Could it lose its competitive position?",
                         "How strong is its market position?", "Does it have an edge over Samsung?", "Are switching costs high?"):
            self.assertTrue(asks_about_a_moat(question), question)
        for question in ("How much revenue comes from Medicare Advantage?", "How big is its leading-edge node revenue?",
                         "What does the cutting-edge chip line earn?", "How large is its edge AI business?", "Does Microsoft Edge make money?",
                         "What are the advantages of the new segment reporting?", "What are its tax advantages?", "What is its biggest risk?"):
            self.assertFalse(asks_about_a_moat(question), question)

    def test_only_the_moat_is_taken_out_of_what_is_missing(self):
        for missing, left in {"its economic moat and CEO pay": "CEO pay", "moat evidence or CEO pay": "CEO pay", "CEO pay": "CEO pay",
                              "its moat type and durability": "", "the economic moat and its sources": "",
                              "revenue and margins": "revenue and margins"}.items():
            self.assertEqual(without_the_moat(missing), left, missing)

    def test_what_else_is_missing_is_still_named(self):
        reply = self.answer("unsupported", {"answer": "{moat_status}.", "missing": "its economic moat and CEO pay"})
        self.assertIn("Not in the report: CEO pay.", reply.content)

    def test_other_questions_and_facts_about_rivals_are_untouched(self):
        text = "Android makers compete hard {quote_moat_2}."
        self.assertEqual(state_moat_status(text, moat("unsupported"), ()), text)
        self.assertEqual(self.answer("unsupported", {"answer": "", "missing": "CEO pay"}, question="CEO pay?").status, "not_in_report")

    def test_a_verified_moat_is_answered_by_its_rating(self):
        reply = self.answer("verified", {"answer": "It has {moat_type}, {moat_evidence}."})
        self.assertTrue(reply.content.startswith("It has High Switching Costs, backed by verified filing quotes."))


class TestWhatTheModelReads(AnswerCase):
    def test_an_old_report_does_not_tell_the_model_there_is_no_moat(self):
        prose = {"pillar_1_business_moat": "Its competitive position is unproven, as the filing does not support a moat.",
                 "bottom_line": "The stance rests on {wacc}, but the lack of a proven moat is a concern."}
        old = record("unsupported", prose_slots=prose)
        self.ask({"answer": ""}, record=old)
        prompt = self.prompts[0]
        self.assertIn("The stance rests on {wacc}.", prompt)
        for text in ("does not support a moat", "lack of a proven moat", "no moat", "Primary economic moat"):
            self.assertNotIn(text, prompt)
        self.assertIn("- Moat: {moat_status}. In full: We could not confirm a moat", prompt)
        self.assertNotIn("pillar 1 business moat", build_context(old).prose)

    def test_the_prose_of_a_report_with_a_finding_is_shown_as_written(self):
        prose = {"pillar_1_business_moat": "The analysis found no moat."}
        for status in ("no_moat", "verified"):
            self.assertEqual(build_context(record(status, prose_slots=prose)).prose["pillar 1 business moat"], "The analysis found no moat.")

    def test_the_rules_name_the_slot(self):
        self.assertIn('write "The report says that {moat_status}."', ReportAnswererAgent.get_system_prompt())


if __name__ == "__main__":
    unittest.main()
