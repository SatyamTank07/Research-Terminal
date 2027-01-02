"""Today's Risk Analyst played from kept replies, on a stored filing of one chunk with made-up model answers: what is
recorded, and that a missing reply stops the run instead of being paid for."""

import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx2
from openai import APIStatusError
from sqlalchemy.exc import OperationalError

from app.agents.shared.filing.narrative_search import NarrativeChunkResult
from app.agents.shared.llm_call import UnreadableReply
from evals.risks import play as player
from evals.risks.play import NotPaid, NotPlayed, play, play_kept
from evals.risks.trace import risk_texts
from tests.evals.risks.test_risk_score import KEY, PROOF, reply, text

AGENT = "app.agents.specialized.risk_analyst"
FIGURE = "We lost 40% of our revenue when that customer left us"
WITH_FIGURE = f"{PROOF} {FIGURE} for a while last year."  # a figure no risk cites brings the repair call


def posts(unpaid=0, failed=()):
    """Stands for the gateway's kept replies; `installed` is the only way it is used."""
    made = SimpleNamespace(unpaid_calls=unpaid, failed={name: "" for name in failed}, errors={"500": len(failed)}, guarding=False)
    made.installed = lambda: patch.object(made, "guarding", True)
    return made


class TestPlay(unittest.TestCase):
    def _play(self, *answers, content=PROOF, gateway=None):
        """`answers` are given to the calls in turn: a reply, or what the call raises."""
        gateway, left = gateway or posts(), list(answers)
        chunk = NarrativeChunkResult(chunk_id="c1", document_id="d", ticker="ACME", fiscal_year=2025, chunk_index=1,
                                     content=content, breadcrumb="b", item="Item 1A", score=1.0)

        def located(ticker, year, item="Item 1A"):
            return ([chunk], "item_label") if (item, year) == ("Item 1A", 2025) else ([], "not_found")

        def call(*_args, **_settings):
            self.assertTrue(gateway.guarding)
            answer = left.pop(0)
            if isinstance(answer, Exception):
                gateway.unpaid_calls += getattr(answer, "status_code", None) == 402
                raise answer
            return answer.text
        with patch(f"{AGENT}.context.locate_section_chunks", side_effect=located), \
                patch(f"{AGENT}.agent_risk_analyst.complete_json", side_effect=call):
            played = play("ACME", 2025, [2025], gateway)
        self.assertEqual(left, [])
        return played

    def _refused(self, status):
        response = httpx2.Response(status, request=httpx2.Request("POST", "http://gateway"))
        return APIStatusError("refused", response=response, body=None)

    def test_the_result_comes_with_the_raw_replies_behind_it(self):
        first, repair = reply("Customers", "Rumours", quote=PROOF), reply("Supply", first=False, quote=FIGURE)
        played = self._play(first, repair, content=WITH_FIGURE)
        self.assertIn(text("Supply"), risk_texts(played.audit))
        self.assertEqual((played.replies.judge, played.replies.repair, played.replies.complete), (first, repair, True))
        alone = self._play(first)
        self.assertEqual((alone.replies.repair, alone.replies.complete), (None, True))

    def test_proposals_our_code_cannot_read_are_counted(self):
        first = reply("Customers")
        first.answer["identified_risks"].append({"risk_title": "No summary"})
        self.assertEqual(self._play(type(first)(json.dumps(first.answer), first.answer)).replies.malformed, 1)

    def test_a_missing_reply_is_no_result_in_either_call(self):
        for answers in ((self._refused(402),), (reply("Customers"), self._refused(402))):
            with self.assertRaises(NotPaid):
                self._play(*answers, content=WITH_FIGURE)

    def test_a_failed_call_is_no_result_and_nothing_to_pay(self):
        for answers, gateway in (((self._refused(500),), None), ((reply("Customers"), self._refused(500)), posts(failed=["k"]))):
            with self.assertRaises(NotPlayed) as told:
                self._play(*answers, content=WITH_FIGURE, gateway=gateway)
            self.assertNotIsInstance(told.exception, NotPaid)

    def test_an_unreadable_first_reply_is_not_scored_as_an_empty_inventory(self):
        with self.assertRaisesRegex(NotPlayed, "cannot be read"):
            self._play(UnreadableReply("cut off"))

    def test_an_unreadable_repair_leaves_the_replies_incomplete(self):
        played = self._play(reply("Customers"), UnreadableReply("cut off"), content=WITH_FIGURE)
        self.assertEqual((risk_texts(played.audit), played.replies.complete), ([text("Customers")], False))


class TestPlayKept(unittest.TestCase):
    def test_it_never_pays_and_tells_when_the_filing_cannot_be_read(self):
        with patch.object(player, "load_filing_catalog", return_value=[2025, 2024]), patch.object(player, "play") as played:
            play_kept(KEY)
        ticker, year, years, gateway = played.call_args.args
        self.assertEqual((ticker, year, years, gateway.pay), ("ACME", 2025, [2025, 2024], False))
        with patch.object(player, "load_filing_catalog", side_effect=OperationalError("s", {}, Exception())), \
                self.assertRaisesRegex(NotPlayed, "cannot be read"):
            play_kept(KEY)


class TestMain(unittest.TestCase):
    def setUp(self):
        app_log = logging.getLogger("finance_agent")  # `main` silences it for the whole process
        self.addCleanup(app_log.setLevel, app_log.level)

    def _main(self, *outcomes, args=()):
        made = []

        def kept(pay):
            made.append(SimpleNamespace(pay=pay, describe=lambda: "calls"))
            return made[-1]
        with patch.object(player, "load_labels", return_value=[KEY]), patch.object(player, "_play", side_effect=outcomes), \
                patch.object(player, "KeptPosts", side_effect=kept), patch.object(player, "balance", side_effect=[9.0, 8.99]), \
                patch("sys.argv", ["play", *args]), patch("builtins.print") as shown:
            code = player.main()
        return code, [one.pay for one in made], "\n".join(str(call.args[0]) for call in shown.call_args_list)

    def test_only_pay_pays_and_only_for_what_is_missing(self):
        self.assertEqual(self._main(NotPaid("x"))[:2], (0, [False]))
        self.assertEqual(self._main("played", args=["--pay"])[:2], (0, [False]))
        self.assertEqual(self._main(NotPlayed("no database"), args=["--pay"])[:2], (0, [False]))
        code, paid, told = self._main(NotPaid("x"), "played", args=["--pay"])
        self.assertEqual((code, paid), (0, [False, True]))
        self.assertIn("Spent $0.0100, balance $8.9900", told)
        self.assertEqual(self._main(NotPaid("x"), NotPlayed("failed"), args=["--pay"])[0], 1)


if __name__ == "__main__":
    unittest.main()
