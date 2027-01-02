"""Today's Auditor played from kept replies, on a stored filing with made-up model answers: what is recorded, and that a
missing reply stops the run instead of being paid for."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

from app.agents.shared.llm_call import UnreadableReply
from evals.audits import play as player
from evals.audits.labels import FilingLabels
from evals.audits.play import JudgeNotPaid, NotPlayed, play, play_kept
from tests.financial_auditor.test_agent_financial_auditor import (
    COMPLETE,
    CREDITS,
    DEBT_NOTES,
    FETCH,
    FOOTNOTES,
    NO_TAGGED_FILING,
    SUPPORTING,
    TAGGED,
    TREE,
    credits_tree,
)
from tests.statement_fixtures import tsla_payloads

FILING = FilingLabels("TSLA", 2025, (), (), ())


def posts(unpaid=0, failed=()):
    """Stands for the gateway's kept replies; `installed` is the only way it is used."""
    made = SimpleNamespace(unpaid_calls=unpaid, failed={name: "" for name in failed}, errors={"500": len(failed)})
    made.guarding = False
    made.installed = lambda: patch.object(made, "guarding", True)
    return made


class TestPlay(unittest.TestCase):
    def _play(self, *one_offs, answer=None, gateway=None, before=None):
        """`before` runs inside the number extraction, `answer` stands for the judge call."""
        gateway = gateway or posts()

        def extraction(*_args, **settings):
            self.extraction_settings = settings
            self.assertTrue(gateway.guarding)  # the extraction pays by itself when nothing stops it
            if before:
                before(gateway)
            return NO_TAGGED_FILING

        reply = json.dumps({"normalization_adjustments": list(one_offs), "restatement_notes": []})

        def judge(*args, **settings):
            self.asked = args
            self.assertTrue(gateway.guarding)
            if isinstance(answer, Exception):
                raise answer
            return answer(*args, **settings) if answer else reply
        with patch(TAGGED, side_effect=extraction), patch(TREE, side_effect=lambda *_: credits_tree()), patch(FETCH, return_value=tsla_payloads()), patch(FOOTNOTES, return_value=[]), \
                patch(DEBT_NOTES, return_value=[]), patch(SUPPORTING, return_value=[]), patch(COMPLETE, side_effect=judge) as self.calls:
            return play("TSLA", 2025, [2025], gateway)

    def test_what_the_judge_was_given_and_proposed_is_recorded(self):
        unprinted = {**CREDITS, "label": "Unheard of", "amount": 7777.0}
        played = self._play(CREDITS, unprinted, {"label": "no amount"})
        self.assertIn("tsla-is", played.pool)
        self.assertIn(played.pool["tsla-is"].splitlines()[0], " ".join(map(str, self.asked)))
        self.assertEqual([item.label for item in played.proposed], [CREDITS["label"], "Unheard of"])
        self.assertEqual([entry["label"] for entry in played.rejected], ["Unheard of"])
        self.assertTrue(played.rejected[0]["rejection"])
        self.assertEqual((played.malformed_adjustments, played.judge_unreadable), (1, False))
        year = next(year for year in played.audit.earnings_quality if year.fiscal_year == 2025)
        self.assertEqual([item.amount for item in year.adjustments], [1993.0])

    def test_an_answer_that_is_no_list_counts_as_unreadable(self):
        self.assertEqual(self._play(answer=lambda *_a, **_s: '{"normalization_adjustments": {"label": "A"}}').malformed_adjustments, 1)
        self.assertEqual(self._play(answer=lambda *_a, **_s: "{}").malformed_adjustments, 0)

    def test_only_the_judge_is_asked_and_the_extraction_reads_its_own_kept_replies(self):
        self._play()
        self.assertEqual(self.calls.call_count, 1)  # the summary is written in code
        self.assertEqual(self.extraction_settings["cache_dir"], player.CACHE_DIR)
        self.assertIsNotNone(self.extraction_settings["llm"])

    def test_a_missing_judge_reply_is_told_apart_from_a_missing_extraction_reply(self):
        gateway = posts()

        def refused(*_args, **_settings):
            gateway.unpaid_calls += 1
            raise RuntimeError("402")
        with self.assertRaises(JudgeNotPaid):
            self._play(answer=refused, gateway=gateway)

        def missing(held):
            held.unpaid_calls += 1
        with self.assertRaisesRegex(NotPlayed, "number extraction") as raised:
            self._play(before=missing)
        self.assertNotIsInstance(raised.exception, JudgeNotPaid)
        self.assertEqual(self.calls.call_count, 0)

    def test_a_failed_call_is_no_result(self):
        with self.assertRaisesRegex(NotPlayed, "no reply"):
            self._play(answer=RuntimeError("500"), gateway=posts(failed=["call"]))

    def test_an_unreadable_reply_is_told(self):
        played = self._play(answer=UnreadableReply("cut off"))
        self.assertTrue(played.judge_unreadable)
        self.assertEqual(played.proposed, [])


class TestPlayKept(unittest.TestCase):
    def _play(self, years, played):
        with patch.object(player, "load_filing_catalog", side_effect=years), patch.object(player, "play", side_effect=played) as self.made:
            return play_kept(FILING)

    def test_it_never_pays(self):
        self.assertEqual(self._play(lambda _: [2025], lambda *_: "played"), "played")
        self.assertFalse(self.made.call_args.args[3].pay)

    def test_what_cannot_be_read_is_not_played(self):
        for years, played, why in ((OperationalError("s", {}, Exception()), None, "cannot be read"),
                                   (lambda _: [2025], OperationalError("s", {}, Exception()), "cannot be read"),
                                   (lambda _: [2025], ValueError("no revenue"), "no audit: no revenue")):
            with self.assertRaisesRegex(NotPlayed, why):
                self._play(years, played)


class TestCommand(unittest.TestCase):
    def _run(self, *args, kept):
        with patch.object(player, "load_labels", return_value=[FILING]), patch.object(player, "play_kept", side_effect=[kept]), \
                patch.object(player, "load_filing_catalog", return_value=[2025]), patch.object(player, "play") as self.played, \
                patch.object(player, "balance", side_effect=[5.0, 4.9]) as self.balance, \
                patch.object(player, "shown_to_admin") as self.shown, patch.object(player.logging, "getLogger"), \
                patch("sys.argv", ["play", *args]), patch("builtins.print") as shown:
            self.assertEqual(player.main(), 0)
        return "\n".join(str(call.args[0]) for call in shown.call_args_list)

    def test_only_a_missing_judge_reply_is_paid_for_and_only_when_asked(self):
        for args, kept, paid in (((), JudgeNotPaid("gone"), 0), (("--pay",), JudgeNotPaid("gone"), 1),
                                 (("--pay",), NotPlayed("no catalog"), 0), (("--pay",), None, 0)):
            self._run(*args, kept=kept)
            self.assertEqual(self.played.call_count, paid, (args, kept))
            self.assertEqual(self.shown.call_count, paid, (args, kept))  # no paid call goes unseen
            self.assertEqual(self.balance.called, isinstance(kept, JudgeNotPaid))

    def test_what_was_spent_is_told(self):
        told = self._run("--pay", kept=JudgeNotPaid("gone"))
        self.assertTrue(self.played.call_args.args[3].pay)
        self.assertIn("1 judge call(s) to pay. Balance $5.0000", told)
        self.assertIn("Spent $0.1000, balance $4.9000", told)


if __name__ == "__main__":
    unittest.main()
