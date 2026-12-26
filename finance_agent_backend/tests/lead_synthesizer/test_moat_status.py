"""How a report states each moat status: in code's words, the same in prose, table, header and prompt."""

import unittest
from unittest.mock import patch

from app.agents.shared.facts import FactList
from app.agents.specialized.business_strategist import SegmentMoat, StrategistDataQuality
from app.agents.specialized.business_strategist.moat_status import blames_the_filing
from app.agents.specialized.lead_synthesizer import LeadSynthesizerAgent
from app.agents.specialized.lead_synthesizer.write import render_write_prompts
from tests.lead_synthesizer.report_fixtures import FULL_PROSE, failing_llm, mock_audit, mock_llm, mock_moat

NOT_CONFIRMED = "We could not confirm a moat: one was proposed, but no quote passed our check. This does not mean the company has none."
SENTENCES = {
    "unsupported": NOT_CONFIRMED,
    "not_assessed": "The moat was not assessed: the qualitative LLM call failed.",
    "no_moat": "Our analysis of the filing found no moat. It sells a commodity.",
}
RATIONALES = {
    "unsupported": "Not confirmed: no quote given for the proposed moat passed our check.",
    "not_assessed": "Not assessed: the qualitative LLM call failed.",
    "no_moat": "It sells a commodity.",
}
LABELS = {"unsupported": "Not confirmed", "not_assessed": "Not assessed", "no_moat": "No moat found"}
SECONDARY = {"unsupported": "None confirmed", "not_assessed": "Not assessed", "no_moat": "None confirmed"}


def moat(status, **update):
    if status == "verified":
        return mock_moat().model_copy(update=update)
    return mock_moat().model_copy(update={
        "moat_assessment": status, "economic_moat_type": "None", "moat_rationale": RATIONALES[status],
        "moat_durability": "Indeterminate", "moat_trajectory": "Indeterminate", **update,
    })


class TestReport(unittest.TestCase):
    def report(self, status, route, llm=None):
        synthesizer = LeadSynthesizerAgent()
        with patch.object(synthesizer, "_get_llm", return_value=llm or mock_llm(FULL_PROSE)), \
                patch("app.agents.shared.citations.resolve_chunk_metadata", return_value={}):
            return synthesizer.synthesize(ticker="aapl", company_name="Apple Inc.", fiscal_year=2025, query_type=route,
                                          business_moat=moat(status), financial_audit=mock_audit())

    def test_code_states_the_status_once_in_front_of_the_moat_section(self):
        headings = {"full_10k_report": "### Pillar 1: Business Architecture & Competitive Moat",
                    "business_moat_only": "## 3. Economic Moat Deconstruction"}
        for status, sentence in SENTENCES.items():
            for route, heading in headings.items():
                with self.subTest(status=status, route=route):
                    report = self.report(status, route)
                    self.assertIn(f"{heading}\n\n{sentence}", report.full_markdown_report)
                    self.assertEqual(report.full_markdown_report.count(sentence), 1)
                    self.assertTrue(report.three_pillar_thesis.pillar_1_business_moat.startswith(sentence))
                    self.assertFalse(any(sentence in text for text in report.prose_slots.values()))  # not the writer's words

    def test_the_writers_own_verdict_is_removed_only_while_the_moat_is_open(self):
        prose = FULL_PROSE.model_copy(update={
            "pillar_1_business_moat": "Its competitive position is unproven. It sells phones worldwide.",
            "business_commentary": "The filing does not support a moat. It competes with Samsung."})
        for status in (*SENTENCES, "verified"):
            for route in ("full_10k_report", "business_moat_only"):
                with self.subTest(status=status, route=route):
                    markdown = self.report(status, route, mock_llm(prose)).full_markdown_report
                    is_open = status in ("unsupported", "not_assessed")
                    self.assertEqual("does not support a moat" not in markdown, is_open)
                    self.assertIn("It competes with Samsung.", markdown)

    def test_table_and_header_carry_the_label(self):
        for status, label in LABELS.items():
            with self.subTest(status=status):
                markdown = self.report(status, "business_moat_only").full_markdown_report
                self.assertIn(f"**Primary Moat**: **{label}** |", markdown)
                self.assertIn(f"| Primary moat | **{label}** |", markdown)
                self.assertIn(f"| Secondary moats | {SECONDARY[status]} |", markdown)
                self.assertNotIn("**None**", markdown)

    def test_a_verified_moat_reads_as_before(self):
        report = self.report("verified", "business_moat_only")
        self.assertIn("| Primary moat | **High Switching Costs** (verified) |", report.full_markdown_report)
        self.assertIn("| Secondary moats | None identified |", report.full_markdown_report)
        self.assertEqual(report.three_pillar_thesis.pillar_1_business_moat, FULL_PROSE.pillar_1_business_moat)

    def test_without_the_writer_the_status_is_still_right(self):
        for status, sentence in SENTENCES.items():
            for route in ("full_10k_report", "business_moat_only"):
                with self.subTest(status=status, route=route):
                    report = self.report(status, route, failing_llm())
                    self.assertEqual(report.three_pillar_thesis.pillar_1_business_moat, sentence)
                    self.assertEqual(report.full_markdown_report.count(sentence), 1)
                    self.assertIn(f"Economic moat: {LABELS[status].lower()}.", report.executive_summary)
                    self.assertNotIn("primary moat as None", report.full_markdown_report)


class TestWriterPrompt(unittest.TestCase):
    def context(self, status, route="full_10k_report", **update):
        return render_write_prompts(
            ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025, available_fiscal_years=[2025], query_type=route,
            user_query="q", year_substituted=False, pipeline_notes=[], facts=FactList(),
            artifacts=dict(business_moat=moat(status, **update), financial_audit=None, forecast=None, dcf_valuation=None,
                           risk_audit=None),
        )[0]

    def test_an_open_moat_is_left_out_of_the_writers_task(self):
        notes = StrategistDataQuality(notes=["Primary moat 'Cost Advantage' had no quote.", "No segment table was found."])
        for status in ("unsupported", "not_assessed"):
            for route in ("full_10k_report", "business_moat_only"):
                with self.subTest(status=status, route=route):
                    context = self.context(status, route, data_quality=notes)
                    self.assertIn(f"- Moat status: {SENTENCES[status]}", context)
                    self.assertIn("5. Whether the company has a moat is an open question here", context)
                    self.assertIn("nothing about a moat (rule 5)", context)
                    for text in ("Primary Economic Moat: None", "Moat Rationale", "core moat thesis", "why the moat classification",
                                 "'Cost Advantage' had no quote"):
                        self.assertNotIn(text, context)
                    self.assertIn("No segment table was found.", context)

    def test_no_moat_is_a_finding_of_the_analysis(self):
        context = self.context("no_moat")
        self.assertIn("5. Our analysis found no moat.", context)
        self.assertIn("- Moat status: Our analysis of the filing found no moat. It sells a commodity.", context)

    def test_a_verified_moat_has_no_rule_and_shows_its_rating(self):
        context = self.context("verified")
        self.assertIn("- Primary Economic Moat: High Switching Costs (Durability: Wide, Trajectory: Expanding; evidence status: verified)",
                      context)
        self.assertIn("- Moat Rationale: Proprietary integrated ecosystem", context)
        self.assertNotIn("\n5. ", context)

    def test_a_proven_segment_moat_is_part_of_the_statement(self):
        segment = SegmentMoat(segment_name="Services", moat_type="Network Effects", moat_rationale="r")
        context = self.context("unsupported", segment_specific_moats=[segment])
        self.assertIn("One segment has a confirmed moat: Services (Network Effects).", context)
        self.assertFalse(blames_the_filing(context.split("- Moat status: ")[1].split("\n")[0]))


if __name__ == "__main__":
    unittest.main()
