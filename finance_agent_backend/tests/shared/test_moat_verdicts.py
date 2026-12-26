"""What the moat screen removes, what it keeps, and where it may cut a sentence in two."""

import json
import unittest
from pathlib import Path

from app.agents.shared.moat_verdicts import cut_verdict, without_moat_verdicts

# Sentences a report writer really wrote about a moat that was only "not confirmed", with what may stay of each.
WRITTEN = {
    "The lack of a proven economic moat raises concerns about long-term sustainability in a rapidly evolving market.": "",
    "Amazon's competitive position remains unproven, with no verified evidence supporting a durable economic moat.": "",
    "However, the lack of a clearly defined competitive advantage raises questions about long-term profitability.": "",
    "Casey’s competitive position remains unproven, as the filing does not support a durable economic moat.": "",
    "However, the lack of a clearly defined competitive advantage raises concerns about long-term sustainability in a highly "
    "competitive environment.": "",
    "Datadog's competitive position remains unproven, with no supported evidence of a durable economic moat.": "",
    "Financially, Lowe's reported free cash flow of {free_cash_flow_FY2026}, indicating some durability, but the lack of a proven "
    "competitive moat raises concerns about long-term sustainability.":
        "Financially, Lowe's reported free cash flow of {free_cash_flow_FY2026}.",
    "The investment stance is cautious due to the lack of a proven competitive moat and negative book equity.": "",
    "A significant improvement in financial stability or a clear competitive advantage would change this view.": "",
    "Lowe's competitive position is currently unproven, with no evidence supporting a durable economic moat.": "",
    "The company is focused on enhancing customer experience through an omnichannel approach, but the lack of a verified "
    "competitive advantage raises questions about its long-term growth potential.":
        "The company is focused on enhancing customer experience through an omnichannel approach.",
    "QNITY's competitive position remains unproven, lacking a clearly defined economic moat.": "",
    "The company has positioned itself to capitalize on emerging technologies, but its competitive advantages are not "
    "well-supported by the filing, leaving its long-term prospects uncertain.":
        "The company has positioned itself to capitalize on emerging technologies.",
    "However, the absence of a proven economic moat raises concerns about long-term competitive positioning.": "",
    "Reddit's current valuation reflects a strong recovery trajectory, but the lack of a durable competitive moat and reliance on "
    "a concentrated revenue stream warrant caution.": "Reddit's current valuation reflects a strong recovery trajectory.",
    "Reddit's competitive position remains unproven, with no verified evidence supporting a durable economic moat.": "",
    "Additionally, the lack of a proven economic moat could exacerbate competitive pressures.": "",
    "TPL's competitive position remains unproven, as the filing does not support a durable economic moat.": "",
}
REMOVED = (
    "Strong network effects protect the marketplace.",
    "High switching costs keep clients in place.",
    "It enjoys a switching-cost advantage.",
    "The company has a cost advantage over its rivals.",
    "Unlike its rivals, the company has a scale advantage.",
    "It competes with larger rivals and holds a clear competitive edge.",
    "Rivals have no answer to its cost advantage.",
    "The industry has high barriers to entry.",
    "Its market position is strong.",
    "While the company has no moat, revenue rose to {revenue_FY2025}.",
    "The company, which has no moat, reported revenue of {revenue_FY2025}.",
    "Although revenue grew, which suggests a moat, margins fell.",
    "It is not only a leader but also has switching costs.",
    'Management calls its brand "a moat no one can cross".',  # not in any verified quote
    # rivals are named, but the advantage is the company's
    "The company differentiates itself from competitors with a strong competitive advantage in logistics.",
    "The company leads its peers with a durable moat.",
    "The company outcompetes rivals with superior scale advantages.",
    "Rivals have failed to erode Tesla's brand advantage.",
    "Competitors have limited ability to match Amazon's network effects.",
    "Peers have lower margins because Lowe's enjoys a cost advantage.",
    "Competitors have weaker brands, giving Apple a durable moat.",
    # what would be left is no sentence
    "The company, but not its rivals, has a moat.",
    "Growth in cloud, but not retail, gives it a moat.",
    "The stores, while many, give no cost advantage.",
    "Sales rose, but margins, which reflect a weak moat, fell.",
    "The company has three strengths: cash; a moat; and scale.",
    "**Switching costs** are high for enterprise customers.",
    "**The company has no moat.**",
    "The threat to its durable competitive advantage is new entrants.",
    # a risk is named, but not to the position: the position is still rated
    "Its scale can reduce costs and strengthen its competitive position.",
    "Its scale can reduce unit costs, a competitive advantage.",
    "Lower prices may pressure margins and widen its competitive advantage.",
    "Tariffs could hurt margins, although its competitive position is strong.",
    "Tariffs could hurt margins and its competitive position is weak.",
    "A higher discount rate would reduce fair value because its competitive position is unproven.",
    "A price war could hurt margins, as there is little evidence of a competitive advantage.",
    "A loss of customers is unlikely given its competitive advantages.",
    "Rivals could erode its formidable competitive advantage.",
    "Rivals could erode its hard-won competitive advantage.",
    "There is no threat to its competitive position.",
    "Nothing threatens its competitive position.",
    "The company is not losing its competitive edge.",
    # the company by name or by description
    "Although rivals have cut prices, Costco retains a cost advantage.",
    "Competitors have higher costs, and Amazon retains a scale advantage.",
    "Peers have weaker networks, so Visa enjoys strong network effects.",
    "Medtronic is a global company that holds strong competitive advantages.",
    "The main concern is not leverage but the lack of a moat.",
    "The main concern is not leverage, but the lack of a moat.",
)
KEPT = (
    "The company competes with Home Depot on price, service and range.",
    "Competition is intense, and customers can change supplier at any time.",
    "Larger rivals enjoy cost advantages and deeper ranges.",
    "The company competes with global retailers that have a scale advantage.",
    "It competes against rivals with greater scale advantages.",
    "Competitors' cost advantages could pressure margins.",
    "A price war would hand larger rivals a cost advantage.",
    "Financial durability is moderate, with free cash flow at {free_cash_flow_FY2026}.",
    "Operating cash flow was {operating_cash_flow_FY2025}, indicating strong cash flow durability.",
    "A failed launch could weaken its competitive position.",
    "Failure to innovate could result in a loss of its competitive position.",
    "Intense competition threatens its competitive position.",
    "The biggest risk is losing its competitive advantage to new entrants.",
    "Tariffs could hurt sales, margins and its competitive position.",
    "Rivals with cost advantages are gaining share.",
    "The company loses customers to rivals with cost advantages.",
    "Growth slowed because of competitors with cost advantages.",
    "There are larger competitors with cost advantages.",
    "The company lags larger rivals with cost advantages.",
    "A price war could cost the company its competitive edge.",
    "Failure to hire engineers may harm its reputation and competitive position.",
    "Delays could hurt sales, damage its brand and weaken its competitive position.",
    "Its peers, which have cost advantages, are growing faster.",
    "Larger rivals such as Target and Walmart have scale, capital and cost advantages.",
    "The company faces pressure from larger competitors with a scale advantage.",
    "The company takes advantage of tax credits.",
    "The balance sheet position is strong.",
    "The company faces competition from niche players, which complicates its ability to maintain pricing power.",
)
CUT = {
    "The company has no clear moat, but free cash flow was {free_cash_flow_FY2025}.": "Free cash flow was {free_cash_flow_FY2025}.",
    "Its moat is unproven; however, the company holds net cash of {net_cash_FY2025}.": "The company holds net cash of {net_cash_FY2025}.",
    "The company has no clear moat but generates strong cash.": "",  # the second half has no subject of its own
    "The company has no clear moat; this is offset by its cash.": "",
    "Revenue rose to {revenue_FY2025}; its moat is unproven; margins fell.": "Revenue rose to {revenue_FY2025}; margins fell.",
    "Revenue rose to {revenue_FY2025}, while its moat stays unproven.": "Revenue rose to {revenue_FY2025}.",
    "The company sells tools, which account for most revenue, but lacks a moat.":
        "The company sells tools, which account for most revenue.",
    "The view hinges on {wacc}, but the lack of a moat is a concern.": "The view hinges on {wacc}.",
    "Although margins widened but its moat is unproven.": "",
    "**Economic moat** remains unproven, but revenue grew.": "Revenue grew.",
    "The insurer writes policies in 40 states; it has no moat.": "The insurer writes policies in 40 states.",
    "Demand stays firm, but the moat is narrow.": "Demand stays firm.",
    "Margins are strong, but without a moat, they may not last.": "Margins are strong.",
    "Free cash flow covers the dividend, but in our view, the moat is unproven.": "Free cash flow covers the dividend.",
    "The company has net cash, but as a smaller player, it lacks a moat.": "The company has net cash.",
    "Net debt, while elevated, is falling, but the moat is unproven.": "Net debt, while elevated, is falling.",
    "Larger rivals have cost advantages, but the company has network effects.": "Larger rivals have cost advantages.",
}


class TestOneSentence(unittest.TestCase):
    def test_written_sentences(self):
        for sentence, left in WRITTEN.items():
            with self.subTest(sentence):
                self.assertEqual(cut_verdict(sentence), left)

    def test_a_verdict_goes_whether_it_praises_or_criticises(self):
        for sentence in REMOVED:
            with self.subTest(sentence):
                self.assertEqual(cut_verdict(sentence), "")

    def test_facts_stay_word_for_word(self):
        for sentence in KEPT:
            with self.subTest(sentence):
                self.assertEqual(cut_verdict(sentence), sentence)

    def test_a_mixed_sentence_is_cut_only_where_a_full_sentence_is_left(self):
        for sentence, left in CUT.items():
            with self.subTest(sentence):
                self.assertEqual(cut_verdict(sentence), left)
                self.assertTrue(not left or (left[0].isupper() or left[0] == "{") and left.endswith("."))

    def test_the_filings_own_words_stay_in_quotation_marks(self):
        quotes = ("We believe our brand is a competitive advantage in every market we serve.",)
        said = 'The filing says "our brand is a competitive advantage in every market".'
        self.assertEqual(cut_verdict(said, quotes), said)
        self.assertEqual(cut_verdict(said), "")
        self.assertEqual(cut_verdict(said.replace(".", ", which proves its moat."), quotes), said)


class TestUnseenSentences(unittest.TestCase):
    """Twenty sentences written from the rule alone by someone who had not seen the screen, labels checked by a person.
    The screen scored 20 of 20 the first time; a miss here is a rule that broke, not a sentence to patch."""

    def test_each_is_kept_cut_or_removed_as_labelled(self):
        for item in json.loads(Path(__file__).with_name("unseen_moat_sentences.json").read_text(encoding="utf-8")):
            with self.subTest(item["id"], why=item["why"]):
                self.assertEqual(cut_verdict(item["sentence"], item["verified_quotes"]), item["kept"])


class TestText(unittest.TestCase):
    def test_a_risk_to_the_competitive_position_is_not_a_verdict(self):
        text = "Losing the contract could weaken its competitive position. Margins fell."
        self.assertEqual(without_moat_verdicts(text), (text, 0, ()))

    def test_a_sentence_that_points_back_at_a_removed_one_goes_too(self):
        text = "The company has no moat. This raises concerns about growth. Margins fell."
        self.assertEqual(without_moat_verdicts(text), ("Margins fell.", 2, ()))
        text = "Revenue grew, but it has no moat. This raises concerns about growth. Margins fell."
        self.assertEqual(without_moat_verdicts(text), ("Revenue grew. Margins fell.", 1, ("Revenue grew.",)))
        for text, left in {  # these point at what stayed, or name their own subject
            "It has no moat, but revenue grew. This supports the stance.": "Revenue grew. This supports the stance.",
            "Revenue grew, which suggests a moat, but margins fell. This raises concerns.": "Revenue grew, but margins fell. This raises concerns.",
            "Revenue grew; the moat is unproven; margins fell. This reflects wages.": "Revenue grew; margins fell. This reflects wages.",
            "Revenue grew, but it has no moat. This increased capital spending weighs on cash.":
                "Revenue grew. This increased capital spending weighs on cash.",
        }.items():
            with self.subTest(text):
                self.assertEqual(without_moat_verdicts(text).text, left)
        points_at_a_fact = "Margins fell. This raises concerns about growth."
        self.assertEqual(without_moat_verdicts(points_at_a_fact), (points_at_a_fact, 0, ()))

    def test_counts_layout_and_what_leaned_on_a_removed_sentence(self):
        text = ("- **Moat:** It has no moat. This raises concerns. However, revenue rose.\n- Switching costs are high.\n\n"
                "Sales grew, but its moat is unproven. It competes with Target.")
        self.assertEqual(without_moat_verdicts(text), (
            "- Revenue rose.\n\nSales grew. It competes with Target.", 3, ("Sales grew.",)))

    def test_bold_text_is_a_label_only_in_front_of_a_sentence(self):
        for text, left in {
            "**The company has no moat.**\nIt sells tools.": "It sells tools.",
            "**Economic moat**\nIt has no moat.": "",
            "- **Switching costs** are high.\n- **Pricing** is flat.": "- **Pricing** is flat.",
            "**It has no moat.** Revenue rose.": "Revenue rose.",
            "**Business** It has no moat. It sells tools.": "**Business** It sells tools.",
        }.items():
            with self.subTest(text):
                screened = without_moat_verdicts(text)
                self.assertEqual((screened.text, screened.removed > 0), (left, True))

    def test_text_without_a_verdict_is_untouched(self):
        text = "**Business** It sells tools.\n\n- It competes with Target. This is a crowded market."
        self.assertEqual(without_moat_verdicts(text), (text, 0, ()))


if __name__ == "__main__":
    unittest.main()
