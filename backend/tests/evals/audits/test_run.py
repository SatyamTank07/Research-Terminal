"""Where a missed one-off was lost, and what the runner prints."""

import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.agents.specialized.business_strategist import FilingChunk
from app.agents.specialized.financial_auditor.judge import AuditProposal
from app.agents.specialized.financial_auditor.modules.earnings_normalization import OneOffCandidate
from app.agents.specialized.financial_auditor.modules.earnings_normalization.candidates import CandidateYear
from evals.audits import run as runner
from evals.audits.matches import Held, Row, fingerprint
from evals.audits.play import JudgeNotPaid, NotPlayed, Played
from evals.audits.trace import CALLED_NORMAL, NOT_GIVEN, NOT_PROPOSED, PARTLY_PROPOSED, REJECTED, UNKNOWN, where_lost
from evals.filing_quotes import LabelQuote
from tests.evals.audits.audit_fixtures import KEY, PROOF, audit, held_by, item, label, matches


class TestWhereLost(unittest.TestCase):
    POOL = {"c1": "| Plant write-down | 300 |\n| Northern plant | 200 |", "c2": "| Gains, net | 200 |\n| Other charges | 400 |"}

    def _lost(self, name, *proposed, kept=(), rejected=(), known=(), pool=None, rows=(), searched=True, year=2025, key=KEY, malformed=0,
              **more):
        pool = self.POOL if pool is None else pool
        proposal = AuditProposal([], [*kept, *proposed], [], [], malformed, malformed_adjustments=malformed)
        played = Played(audit(*kept), pool, proposal, tuple(rejected), **more)
        held = matches(*known, rows=rows, searched=fingerprint(pool) if searched else None)
        return where_lost(key.one_off(year, name), key, held, played)

    def _row(self, *names, row="| Gains, net | 200 |", **more):
        return Row(2025, "c2", row, 200, tuple(Held(name) for name in names), "why", True, **more)

    def test_rejected_by_our_code_with_the_reason(self):
        one = item("Plant write-down", 300)
        reason = {"fiscal_year": 2025, "label": "Plant write-down", "amount": 300.0, "rejection": "recurring"}
        self.assertEqual(self._lost("Northern plant", one, rejected=[reason]), f"{REJECTED}: 'Plant write-down', recurring")
        self.assertIn("not recorded", self._lost("Northern plant", one))

    def test_a_part_that_was_proposed_is_neither_silence_nor_the_whole(self):
        part = item("Northern part", 80)
        known = [held_by(part, ("Northern plant", 80))]
        told = f"{PARTLY_PROPOSED}: 'Northern part', 40% of its amount"
        self.assertEqual(self._lost("Northern plant", kept=[part], known=known), told)
        self.assertEqual(self._lost("Northern plant", part, known=known),
                         f"{told}; our code rejected 'Northern part', the reason is not recorded")
        rest = item("Northern rest", 120)
        both = self._lost("Northern plant", rest, kept=[part], known=[*known, held_by(rest, ("Northern plant", 120))])
        self.assertTrue(both.startswith(f"{REJECTED}: 'Northern rest', the reason is not recorded"), both)

    def test_a_proof_is_shown_in_thousands_as_a_sum_or_in_parts(self):
        def told(one, *parts, shown=("c1",)):
            key = replace(KEY, one_offs=(one, *parts))
            return self._lost(one.name, key=key, pool={chunk: "" for chunk in shown})

        def quoted(one, *quotes, **more):
            return replace(one, quotes=tuple(LabelQuote(chunk, "Item 8", text) for chunk, text in quotes), **more)
        self.assertEqual(told(quoted(label("Fire", 300), ("c1", "| Fire | 300,000 |"))), NOT_PROPOSED)
        total = quoted(label("Awards", 720), ("c1", "| Sales | 372 |"), ("c2", "| Research | 348 |"), amount_calculation="372 + 348 = 720")
        self.assertEqual(told(total, shown=("c1", "c2")), NOT_PROPOSED)
        self.assertTrue(told(total).startswith(NOT_GIVEN))
        whole = quoted(label("Exit", 500), ("c9", "| Exit | 500 |"))
        parts = [quoted(label(name, amount, part_of="Exit"), (name, f"| {name} | {amount} |")) for name, amount in (("North", 300), ("South", 200))]
        self.assertEqual(told(whole, *parts, shown=("North",)), f"{NOT_PROPOSED} (shown in its parts: North)")
        self.assertTrue(told(whole, *parts, shown=("South",)).startswith(NOT_GIVEN))

    def test_given_and_not_proposed(self):
        named = replace(KEY.one_off(2025, "Northern plant"), quotes=(LabelQuote("c1", "Item 8", "| Northern plant | 200 |"),))
        self.assertEqual(self._lost("Northern plant", key=replace(KEY, one_offs=(KEY.one_offs[0], named))), NOT_PROPOSED)
        self.assertEqual(self._lost("Northern plant", pool={"c1": PROOF}), f"{NOT_PROPOSED} (the tables name only the larger item that holds it: 'Plant write-down', 300)")

    def test_a_row_of_one_offs_only_is_a_proof_and_a_mixed_row_is_none(self):
        self.assertTrue(self._lost("Stake sale gain", rows=[self._row("Stake sale gain", "Plant write-down")]).startswith(NOT_PROPOSED))
        mixed = self._lost("Stake sale gain", rows=[self._row("Stake sale gain", "Yearly restructuring")])
        self.assertTrue(mixed.startswith(NOT_GIVEN))
        self.assertIn("mixed with other costs: | Gains, net | 200 |", mixed)
        self.assertTrue(self._lost("Stake sale gain", rows=[self._row("Stake sale gain", row="| Gone | 1 |")]).startswith(NOT_GIVEN))

    def test_not_given_needs_a_search_of_the_very_same_tables(self):
        self.assertEqual(self._lost("Warehouse fire", year=2024), f"{NOT_GIVEN}: it stands in Item 8, outside the tables shown")
        self.assertIn("nobody has searched", self._lost("Warehouse fire", year=2024, searched=False))

    def test_an_amount_the_model_was_asked_about_was_called_normal(self):
        asked = (OneOffCandidate("c1", "Write-down", "asset impairment charges", {2025: CandidateYear(300, "c9")}),)
        self.assertEqual(self._lost("Plant write-down", candidates=asked), CALLED_NORMAL)
        self.assertEqual(self._lost("Northern plant", candidates=asked), f"{CALLED_NORMAL} (in 'Plant write-down', 300)")
        self.assertEqual(self._lost("Plant write-down", candidates=()), NOT_PROPOSED)

    def test_nothing_is_guessed(self):
        fire = KEY.one_off(2024, "Warehouse fire")
        self.assertTrue(where_lost(fire, KEY, matches(), None).startswith(UNKNOWN))
        open_item, other = item("Impairment", 77), item("Something", 88)
        for told, why in (
                (self._lost("Northern plant", judge_unreadable=True), "could not be read"),
                (self._lost("Northern plant", malformed=1), "1 proposed one-off"),
                (self._lost("Northern plant", open_item), "not matched yet"),
                (self._lost("Northern plant", kept=[other], known=[held_by(other, unsure="maybe", could_hold=("Northern plant",))]), "unsure match"),
                (self._lost("Stake sale gain", rows=[self._row("Stake sale gain", unsure="maybe")]), "unsure whether this row")):
            self.assertTrue(told.startswith(UNKNOWN), told)
            self.assertIn(why, told)


class TestRunner(unittest.TestCase):
    def setUp(self):
        app_log = logging.getLogger("finance_agent")  # the runner silences it for the whole process
        self.addCleanup(app_log.setLevel, app_log.level)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.baseline = Path(folder.name) / "audits.json"

    def _run(self, played, *args, key=KEY, known=None, saved=None, saved_year=2025, stored=PROOF):
        report = SimpleNamespace(fiscal_year=saved_year, outputs={"financial_audit": saved}) if saved else None
        chunk = FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="table", item="Item 8", content=stored)
        with patch.object(runner, "load_labels", return_value=[key]), \
                patch.object(runner, "load_matches", return_value={key.name: known or matches()}), \
                patch.object(runner, "play_kept", side_effect=[played]), patch.object(runner, "load_report", return_value=report), \
                patch.object(runner, "stored_chunks", return_value=[chunk]), \
                patch.object(runner.baseline, "BASELINE", self.baseline), \
                patch("sys.argv", ["run", *args]), patch("builtins.print") as shown:
            code = runner.main()
        return code, "\n".join(str(call.args[0]) for call in shown.call_args_list)

    def _played(self, *kept, proposed=(), rejected=(), pool=None):
        return Played(audit(*kept), pool or {"c1": PROOF}, AuditProposal([], [*kept, *proposed], [], [], 0), tuple(rejected))

    def test_a_replayed_audit_is_scored_and_every_item_named(self):
        turned_down = item("Northern plant", 200)
        played = self._played(item("Yearly restructuring", 250), item("Stake sale gain", 500, "inflated"), proposed=[turned_down],
                              rejected=[{"fiscal_year": 2025, "label": "Northern plant", "amount": 200.0, "rejection": "not printed"}])
        code, told = self._run(played)
        self.assertEqual(code, 0)
        for part in ("scored: today's Auditor", "recall: 1 of 4", "NORMAL COST: FY2025 'Yearly restructuring' 250", "RIGHT: FY2025 'Stake sale gain'",
                     "ERROR, wrong place", "MISSED: FY2025 Northern plant, 200", f"{REJECTED}: 'Northern plant', not printed",
                     "proposed, rejected by our code: FY2025 'Northern plant' 200 -> Northern plant (one-off, 200); not printed",
                     "MISSED WARNING: inventory", "== all filings ==", "a trial, not a reliable score", "2 match(es) made by code"):
            self.assertIn(part, told)
        for part in ("LABEL PROBLEM ACME", "OUT OF DATE", "not yet checked"):
            self.assertNotIn(part, told.replace("LABEL PROBLEM ACME FY2025, FY2024 Warehouse fire", ""))

    def test_an_open_item_asks_for_a_match_and_only_the_flags_are_scored(self):
        code, told = self._run(self._played(item("Impairment", 77)))
        self.assertEqual(code, 0)
        self.assertIn('TO MATCH {"fiscal_year": 2025, "item": "Impairment", "amount": 77.0}', told)
        self.assertIn(fingerprint({"c1": PROOF}), told)
        self.assertNotIn("recall", told)
        self.assertIn("RIGHTLY SILENT", told)

    def test_the_saved_report_is_scored_when_today_cannot_be_played(self):
        for error, state in ((JudgeNotPaid("not kept"), "OUT OF DATE"), (NotPlayed("no catalog"), "MAYBE OUT OF DATE")):
            code, told = self._run(error, saved=audit(item("Plant write-down", 300)))
            self.assertEqual(code, 0)
            self.assertIn(f"THE SAVED REPORT, {state}: {error}", told)
            self.assertIn("the saved report does not hold what the model was given", told)

    def test_nothing_to_score_is_a_failure(self):
        for more in ({}, {"saved": audit(), "saved_year": 2024}):
            code, told = self._run(NotPlayed("no catalog"), **more)
            self.assertEqual(code, 1)
            self.assertIn("scored: nothing", told)

    def test_a_filing_with_flags_only(self):
        code, told = self._run(self._played(item("Anything", 5)), key=replace(KEY, one_offs=(), base=()))
        self.assertEqual(code, 0)
        self.assertIn("not labelled for this filing", told)
        self.assertIn("taken out, not scored: FY2025 'Anything' 5", told)
        self.assertNotIn("recall", told)

    def test_open_checks_and_moved_quotes_are_told(self):
        one = item("Impairment", 300)
        unsure = replace(held_by(one, ("Plant write-down", 290), unsure="two plants"), user_checked=False)
        key = replace(KEY, flags=(replace(KEY.flags[0], user_checked=False), *KEY.flags[1:]))
        _, told = self._run(self._played(one), known=matches(unsure), key=key, stored="Another text.")
        for part in ("1 label(s) not yet checked", "1 match(es) by a reader not yet checked", "UNSURE: two plants",
                     "Plant write-down (one-off, 290 of 300)", "LABEL PROBLEM ACME"):
            self.assertIn(part, told)

    KEY_IN_PLACE = replace(KEY, one_offs=KEY.one_offs[:-1])  # the last label stands in a chunk these tests do not store

    def test_a_saved_baseline_names_what_a_later_run_changed(self):
        code, told = self._run(self._played(item("Yearly restructuring", 250)), "--save-baseline", key=self.KEY_IN_PLACE)
        self.assertEqual((code, self.baseline.exists()), (0, True), told)
        _, told = self._run(self._played(item("Yearly restructuring", 250)), key=self.KEY_IN_PLACE)
        self.assertIn("no change", told)
        _, told = self._run(self._played(item("Stake sale gain", 500, "inflated")), key=self.KEY_IN_PLACE)
        for part in ("BETTER ACME FY2025, one-off FY2025 Stake sale gain: missed -> found",
                     "BETTER ACME FY2025, taken out FY2025 Yearly restructuring: normal cost -> not there",
                     "WORSE ACME FY2025, taken out FY2025 Stake sale gain: not there -> right, wrong place",
                     "one-offs that are not small, found: 0 of 3 -> 1 of 3"):
            self.assertIn(part, told)

    def test_a_baseline_is_refused_when_a_result_is_not_final(self):
        one = item("Impairment", 300)
        open_match = replace(held_by(one, "Plant write-down"), user_checked=False)
        for played, more, why in (
                (self._played(one), {}, "not matched to a label yet"),
                (self._played(one), {"known": matches(open_match)}, "not checked by the user"),
                (self._played(), {"stored": "Another text."}, "a quote is not in chunk"),
                (JudgeNotPaid("not kept"), {"saved": audit()}, "today's Auditor cannot be replayed")):
            code, told = self._run(played, "--save-baseline", key=self.KEY_IN_PLACE, **more)
            self.assertEqual((code, self.baseline.exists()), (1, False))
            self.assertIn(why, told.split("Baseline NOT saved:")[1])

    def test_one_company_is_no_baseline(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self._run(self._played(), "--only", "ACME", "--save-baseline")

    def test_an_unknown_company_is_refused(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            self._run(self._played(), "--only", "NONE")


if __name__ == "__main__":
    unittest.main()
