"""The moat status in words: what each status says, and that none of them blames the filing."""

import ast
import json
import unittest
from pathlib import Path

from app.agents.specialized.business_strategist import BusinessMoatOutput, SegmentMoat
from app.agents.specialized.business_strategist.moat_status import NO_MOAT_RATIONALE, blames_the_filing, moat_wording
from app.services.research_run_store import dump_outputs, load_outputs

SPECIALIZED = Path(__file__).resolve().parents[2] / "app/agents/specialized"
CHIPS = [("Chips", "Cost Advantage")]


def _output(status, rationale="Because.", moat_type="None", segments=()):
    return BusinessMoatOutput(
        ticker="TEST", fiscal_year=2025, business_summary="s", revenue_architecture="r", economic_moat_type=moat_type,
        moat_durability="Indeterminate", moat_trajectory="Indeterminate", moat_rationale=rationale, moat_assessment=status,
        pricing_power_assessment="p", customer_concentration="c",
        segment_specific_moats=[SegmentMoat(segment_name=n, moat_type=t, moat_rationale="r") for n, t in segments],
    )


class TestWording(unittest.TestCase):
    def test_not_confirmed_is_no_finding_about_the_company(self):
        words = moat_wording("unsupported", "None", "Not confirmed: x.", [])
        self.assertEqual(words.sentence, "We could not confirm a moat: one was proposed, but no quote passed our check. "
                                         "This does not mean the company has none.")
        self.assertEqual((words.label, words.chat),
                         ("Not confirmed", "a moat could not be confirmed, which does not mean there is none"))

    def test_not_assessed_gives_the_reason(self):
        words = moat_wording("not_assessed", "None", "Not assessed: the qualitative LLM call failed.", [])
        self.assertEqual(words.sentence, "The moat was not assessed: the qualitative LLM call failed.")
        self.assertEqual((words.label, words.chat), ("Not assessed", "the moat was not assessed"))
        self.assertEqual(moat_wording("not_assessed", "None", "", []).sentence, "The moat was not assessed.")

    def test_no_moat_is_our_finding_with_its_reason(self):
        words = moat_wording("no_moat", "None", "It sells a commodity", [])
        self.assertEqual(words.sentence, "Our analysis of the filing found no moat. It sells a commodity.")
        self.assertEqual((words.label, words.chat), ("No moat found", "the analysis found no moat"))
        self.assertEqual(moat_wording("no_moat", "None", NO_MOAT_RATIONALE, []).sentence, "Our analysis of the filing found no moat.")

    def test_a_verified_moat_leaves_the_prose_to_the_writer(self):
        words = moat_wording("verified", "Network Effects", "More users.", CHIPS)
        self.assertEqual((words.sentence, words.label, words.chat), ("", "Network Effects", "backed by verified filing quotes"))

    def test_a_proven_segment_moat_is_named_beside_the_status(self):
        words = moat_wording("unsupported", "None", "", CHIPS)
        self.assertIn("could not confirm a company-wide moat", words.sentence)
        self.assertTrue(words.sentence.endswith("One segment has a confirmed moat: Chips (Cost Advantage)."))
        self.assertTrue(words.chat.endswith("; one segment has a confirmed moat: Chips (Cost Advantage)"))
        two = moat_wording("no_moat", "None", "", CHIPS + [("Cloud", "Network Effects")])
        self.assertTrue(two.sentence.endswith("Some segments have a confirmed moat: Chips (Cost Advantage) and Cloud (Network Effects)."))

    def test_no_wording_blames_the_filing(self):
        old = "The filing evidences no structural competitive advantage."  # stored by runs saved before
        for status in ("verified", "no_moat", "unsupported", "not_assessed"):
            for segments in ([], CHIPS):
                words = moat_wording(status, "None", old, segments)
                for text in (words.sentence, words.label, words.chat):
                    self.assertFalse(blames_the_filing(text), text)
        self.assertFalse(blames_the_filing(NO_MOAT_RATIONALE))


class TestBlamesTheFiling(unittest.TestCase):
    def test_a_filing_said_to_fall_short_is_blamed(self):
        for text in ("The filing does not support a durable moat.", "The 10-K doesn't describe any advantage.",
                     "The filing provides no evidence of a moat.", "There is no evidence in the filing of pricing power.",
                     "Its advantages are not well-supported by the filing.", "The annual report lacks detail."):
            self.assertTrue(blames_the_filing(text), text)

    def test_a_fact_about_the_company_is_not(self):
        for text in ("It sells a commodity at market prices.", "The company does not own patents.", "",
                     "The filing describes many rivals with similar products.", "No customer is above 10% of sales.",
                     "The filing shows that customers can leave without cost."):
            self.assertFalse(blames_the_filing(text), text)


class TestOutputField(unittest.TestCase):
    def test_a_run_saved_before_the_field_gets_it_from_its_status(self):
        stored = dump_outputs({"business_moat": _output("unsupported", "Not assessed: no proposed moat was supported.")})
        self.assertEqual(stored["business_moat"]["moat_wording"]["label"], "Not confirmed")
        del stored["business_moat"]["moat_wording"]
        loaded = load_outputs(json.loads(json.dumps(stored)))["business_moat"]
        self.assertEqual(loaded.moat_wording.label, "Not confirmed")
        self.assertNotIn("not assessed", loaded.moat_wording.sentence)

    def test_the_words_follow_the_status_and_the_segments(self):
        out = _output("unsupported", segments=CHIPS)
        self.assertIn("Chips (Cost Advantage)", out.moat_wording.sentence)
        self.assertEqual(out.model_copy(update={"moat_assessment": "no_moat"}).moat_wording.label, "No moat found")

    def test_other_agents_read_the_field_and_never_import_the_wording(self):
        for path in SPECIALIZED.rglob("*.py"):
            if "business_strategist" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn("moat_status", node.module or "", str(path))


if __name__ == "__main__":
    unittest.main()
