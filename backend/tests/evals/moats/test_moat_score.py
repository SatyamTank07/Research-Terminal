"""The moat scorer on a made-up company: what counts as right, wrong and missed, where a missed moat was lost, and when a
saved report is out of date."""

import json
import logging
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx2
from openai import APIStatusError
from sqlalchemy.exc import OperationalError

from app.agents.shared.filing.narrative_search import NarrativeChunkResult
from app.agents.specialized.business_strategist import (
    BusinessStrategistAgent,
    FilingChunk,
    SegmentMoat,
    StrategyEvidence,
)
from evals.moats import run as runner
from evals.moats import trace
from evals.moats.labels import COMPANY, DEBATABLE, NOT_SUPPORTED, SUPPORTED, TYPES, FilingLabels, LabelQuote, MoatLabel
from evals.moats.score import (
    FEW,
    LEFT_ALONE,
    MISSED,
    NOT_ASKED,
    NOT_JUDGED,
    NOT_SCORED,
    RIGHT,
    WRONG,
    Score,
    grade,
    proposed_moats,
    reported_moats,
    score,
)
from evals.moats.trace import (
    DROPPED,
    NOT_GIVEN,
    NOT_PROPOSED,
    UNKNOWN,
    Replay,
    Reply,
    freshness,
    kept_reply,
    replay,
    where_lost,
)
from tests.lead_synthesizer.report_fixtures import mock_moat

NETWORK, COST, SWITCHING, BRAND, SCALE = TYPES
PROOF = "Customers stay because moving their data to another provider takes years."


def label(scope, moat, verdict, *quotes):
    quotes = quotes or (PROOF,)
    return MoatLabel(scope, moat, verdict, tuple(LabelQuote("c1", "Item 1", q) for q in quotes), "why", True)


def key(*segment_labels):
    """SWITCHING supported, SCALE debatable, the rest not supported."""
    company = {**{t: NOT_SUPPORTED for t in TYPES}, SWITCHING: SUPPORTED, SCALE: DEBATABLE}
    return FilingLabels("ACME", 2025, ("Cloud", "Retail"),
                        (*(label(COMPANY, moat, verdict) for moat, verdict in company.items()), *segment_labels))


def moat(primary="None", secondary=(), segments=(), notes=(), known=("Cloud", "Retail"), llm_status="ok"):
    made = mock_moat().model_copy(deep=True, update={
        "economic_moat_type": primary, "secondary_moat_types": list(secondary), "business_summary": "Acme runs a cloud.",
        "reportable_segments": list(known), "revenue_lines": [],
        "segment_specific_moats": [SegmentMoat(segment_name=n, moat_type=t, moat_rationale="r") for n, t in segments]})
    made.data_quality.notes.extend(notes)
    made.data_quality.llm_status = llm_status
    return made


def answer(primary=None, secondary=(), segments=(), summary="Acme runs a cloud."):
    def claim(kind, **more):
        return {"type": kind, "evidence": [{"chunk_id": "c1", "quote": PROOF}], **more}
    return {"business_summary": summary, "primary_moat": claim(primary) if primary else None,
            "secondary_moats": [claim(kind) for kind in secondary],
            "segment_moats": [claim(kind, segment_name=name) for name, kind in segments]}


def reply(**parts):
    found = answer(**parts)
    return Reply(json.dumps(found), found)


def outcomes(results):
    return {(r.scope, r.moat): r.outcome for r in results}


class TestGrades(unittest.TestCase):
    def test_company_moats(self):
        found = outcomes(grade(key(), moat(BRAND, [SCALE])))
        self.assertEqual(found, {(COMPANY, BRAND): WRONG, (COMPANY, SCALE): NOT_SCORED, (COMPANY, SWITCHING): MISSED,
                                 (COMPANY, NETWORK): LEFT_ALONE, (COMPANY, COST): LEFT_ALONE})

    def test_an_unreported_debatable_moat_is_not_a_miss(self):
        self.assertEqual(outcomes(grade(key(), moat()))[(COMPANY, SCALE)], NOT_SCORED)

    def test_a_segment_moat_must_match_segment_and_type(self):
        filing = key(label("Cloud", SWITCHING, SUPPORTED))
        report = moat(segments=[("CLOUD segment", SWITCHING), ("Cloud", COST), ("Retail", SWITCHING), ("Cloud Storage", SWITCHING)])
        found = outcomes(grade(filing, report))
        self.assertEqual(found[("Cloud", SWITCHING)], RIGHT)
        self.assertEqual(found[("Cloud", COST)], WRONG)
        self.assertEqual(found[("Retail", SWITCHING)], WRONG)
        self.assertEqual(found[("Cloud Storage", SWITCHING)], NOT_JUDGED)

    def test_a_segment_moat_does_not_count_for_the_company(self):
        report = moat(segments=[("Cloud", SWITCHING)])
        self.assertEqual(outcomes(grade(key(), report))[(COMPANY, SWITCHING)], MISSED)

    def test_a_segment_our_code_never_found_is_no_success(self):
        filing = key(label("Cloud", COST, NOT_SUPPORTED), label("Retail", COST, NOT_SUPPORTED), label("Retail", BRAND, SUPPORTED))
        found = outcomes(grade(filing, moat(known=["Cloud"])))
        self.assertEqual([found[k] for k in (("Cloud", COST), ("Retail", COST), ("Retail", BRAND))], [LEFT_ALONE, NOT_ASKED, MISSED])

    def test_each_reported_moat_carries_its_own_quotes(self):
        report = moat(BRAND, [COST, SCALE], [("Cloud", COST)])
        report.evidence = [StrategyEvidence(claim="primary_moat", subject=BRAND, chunk_id="c", quote="first"),
                           StrategyEvidence(claim="secondary_moat", subject=COST, chunk_id="c", quote="second"),
                           StrategyEvidence(claim="competitive_threat", subject=COST, chunk_id="c", quote="third"),
                           StrategyEvidence(claim="secondary_moat", subject=SCALE, chunk_id="c", quote="fourth"),
                           StrategyEvidence(claim="segment_moat", subject="Cloud", chunk_id="c", quote="fifth")]
        self.assertEqual([c.quotes for c in reported_moats(report, key())], [("first",), ("second",), ("fourth",), ("fifth",)])

    def test_a_malformed_reply_gives_only_what_it_names(self):
        raw = {"primary_moat": "Brand", "secondary_moats": {"type": "brand power", "evidence": {"quote": "q"}},
               "segment_moats": [{"type": SWITCHING}, None, {"type": "None", "segment_name": "Cloud"}]}
        found = proposed_moats(raw, key(), moat())
        self.assertEqual([(c.scope, c.moat, c.quotes) for c in found],
                         [(COMPANY, BRAND, ()), (COMPANY, BRAND, ("q",)), ("unnamed segment", SWITCHING, ())])

    def test_a_proposal_finds_its_segment_as_the_strategist_does(self):
        raw = answer(segments=[("Cloud Services", SWITCHING)])
        self.assertEqual([c.scope for c in proposed_moats(raw, key(), moat())], ["Cloud"])
        self.assertEqual([c.scope for c in proposed_moats(raw, key(), moat(known=[]))], ["Cloud Services"])


class TestTotals(unittest.TestCase):
    def test_counts(self):
        filing = key(label("Cloud", SWITCHING, SUPPORTED), label("Cloud", COST, NOT_SUPPORTED))
        results = grade(filing, moat(SWITCHING, [BRAND], [("Retail", COST), ("Elsewhere", COST)]))
        self.assertEqual(score([r for r in results if r.scope == COMPANY]), Score(1, 1, 0, 2, 3))
        # an unlabelled type is wrong, but it is no "not supported" label; an unknown segment counts nowhere
        self.assertEqual(score([r for r in results if r.scope != COMPANY]), Score(0, 1, 1, 1, 1))

    def test_shares_show_their_counts_and_zero_is_no_score(self):
        text = "\n".join(Score(1, 1, 2, 3, 4).describe())
        for part in ("1 of 2 reported moats are right (50%)", "1 of 3 supported moats were found (33%)", "3 of 4 moats"):
            self.assertIn(part, text)
        empty = "\n".join(Score(0, 0, 0, 0, 0).describe())
        self.assertEqual(empty.count("nothing to score"), 3)
        self.assertNotIn("%", empty)

    def test_a_group_with_few_supported_moats_says_so(self):
        self.assertIn("too few labels", "\n".join(Score(FEW - 2, 0, 1, 0, 0).describe()))
        self.assertNotIn("too few labels", "\n".join(Score(FEW - 1, 0, 1, 0, 0).describe()))


class TestWhereLost(unittest.TestCase):
    def _lost(self, answered, played, *quotes, report=None, scope=COMPANY):
        return where_lost(label(scope, SWITCHING, SUPPORTED, *quotes), key(), report or moat(), answered, played)

    def _played(self, prompt, same=True):
        return Replay(prompt, same, moat())

    def test_proposed_and_dropped_names_our_note_on_this_moat_only(self):
        ours = f"Secondary moat '{SWITCHING}' dropped: no verified filing quote."
        segment = f"Segment moat for 'Cloud' dropped: no verified quote naming the segment and evidencing {SWITCHING}."
        report = moat(notes=[ours, f"Primary moat '{BRAND}' had no quote.", segment, segment.replace(SWITCHING, COST),
                             segment.replace("Cloud", "Retail")])
        self.assertEqual(self._lost(reply(secondary=[SWITCHING]), None, report=report), f"{DROPPED}: {ours}")
        for name in ("Cloud", "Cloud Services"):
            found = self._lost(reply(segments=[(name, SWITCHING)]), None, report=report, scope="Cloud")
            self.assertEqual(found, f"{DROPPED}: {segment}")

    def test_proposed_for_a_segment_only_is_not_proposed_for_the_company(self):
        self.assertEqual(self._lost(reply(segments=[("Cloud", SWITCHING)]), self._played(f"x. {PROOF} y")), NOT_PROPOSED)

    def test_the_proof_was_given_or_not(self):
        other = "Renewing costs far less than leaving us."
        self.assertEqual(self._lost(reply(primary=BRAND), self._played("Other text.")), f"{NOT_GIVEN}: it stands in Item 1")
        half = self._lost(reply(primary=BRAND), self._played(PROOF), PROOF, other)
        self.assertTrue(half.startswith(UNKNOWN) and "only part of the proof" in half)
        nearly = PROOF.replace("another", "some")
        self.assertTrue(self._lost(reply(primary=BRAND), self._played(nearly)).startswith(NOT_GIVEN))

    def test_only_a_decisive_quote_is_the_proof(self):
        backing = LabelQuote("c2", "Item 1", "We are proud of our loyal customers.", decisive=False)
        supported = MoatLabel(COMPANY, SWITCHING, SUPPORTED, (backing, LabelQuote("c1", "Item 1A", PROOF)), "why", True)
        found = where_lost(supported, key(), moat(), reply(primary=BRAND), self._played(backing.quote))
        self.assertEqual(found, f"{NOT_GIVEN}: it stands in Item 1A")

    def test_nothing_is_guessed(self):
        given = self._played(PROOF)
        named = Reply("", {"primary_moat": {"type": "Customer captivity"}})
        for found in (self._lost(None, given), self._lost(reply(primary=BRAND), None), self._lost(named, given),
                      self._lost(reply(primary=BRAND), self._played(PROOF, same=False)),
                      self._lost(reply(primary=BRAND), self._played(PROOF, same=None)),
                      self._lost(reply(primary=BRAND), given, report=moat(known=[]), scope="Cloud")):
            self.assertTrue(found.startswith(UNKNOWN), found)


class TestKeptReply(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def _keep(self, name, content):
        (self.folder / f"{name}.json").write_text(json.dumps({"choices": [{"message": {"content": content}}]}))

    def test_the_reply_is_known_by_its_summary(self):
        (self.folder / "embedding.json").write_text('{"data": []}')
        (self.folder / "broken.json").write_text("not json")
        self._keep("other", json.dumps(answer(BRAND, summary="Another company.")))
        self.assertIsNone(kept_reply(moat(), self.folder))
        self._keep("ours", json.dumps(answer(SWITCHING)))
        self.assertEqual(kept_reply(moat(), self.folder).answer["primary_moat"]["type"], SWITCHING)

    def test_two_different_replies_with_one_summary_prove_nothing(self):
        self._keep("one", json.dumps(answer(SWITCHING)))
        self._keep("same", json.dumps(answer(SWITCHING)))
        self.assertIsNotNone(kept_reply(moat(), self.folder))
        self._keep("two", json.dumps(answer(BRAND)))
        self.assertIsNone(kept_reply(moat(), self.folder))


class TestReplay(unittest.TestCase):
    """Today's real Strategist on a stored filing of one chunk, with the model's answer taken from the kept reply."""

    CONTEXT = "app.agents.specialized.business_strategist.context"

    def _play(self, kept, **model):
        item1 = NarrativeChunkResult(chunk_id="c1", document_id="d", ticker="ACME", fiscal_year=2025, chunk_index=1,
                                     content=PROOF, breadcrumb="b", item="Item 1", score=1.0)
        filing = [FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="narrative", item="Item 1", content=PROOF)]
        with patch(f"{self.CONTEXT}.locate_section_chunks", return_value=([item1], "item_label")), \
                patch(f"{self.CONTEXT}.load_filing_chunks", return_value=filing) as loaded, \
                patch.object(BusinessStrategistAgent, "_run_judgement_llm", **model):
            played = replay("ACME", 2025, kept)
        loaded.assert_called_once_with("ACME", 2025)
        self.assertIn(PROOF, played.prompt)
        self.assertEqual(played.moat.business_summary, "Acme runs a cloud.")  # the kept reply is played in any case
        return played.same_request

    def _refused(self, status):
        response = httpx2.Response(status, request=httpx2.Request("POST", "http://gateway"))
        return APIStatusError("refused", response=response, body=None)

    def test_only_the_very_same_reply_proves_the_same_request(self):
        kept = reply(primary=SWITCHING)
        self.assertIs(self._play(kept, return_value=kept.text), True)
        self.assertIs(self._play(kept, return_value=reply(primary=BRAND).text), False)

    def test_only_a_refused_call_proves_another_request(self):
        kept = reply(primary=SWITCHING)
        self.assertIs(self._play(kept, side_effect=self._refused(402)), False)
        self.assertIsNone(self._play(kept, side_effect=self._refused(500)))
        self.assertIsNone(self._play(kept, side_effect=RuntimeError("no connection")))

    def test_it_runs_where_nothing_can_be_paid(self):
        kept = reply(primary=SWITCHING)
        with patch.object(trace, "KeptPosts") as posts:
            guard = posts.return_value.installed.return_value
            inside = lambda *_: self.assertTrue(guard.__enter__.called and not guard.__exit__.called) or kept.text  # noqa: E731
            self.assertIs(self._play(kept, side_effect=inside), True)
        posts.assert_called_once_with(pay=False)

    def test_out_of_date_when_the_request_or_the_kept_moats_differ(self):
        now = moat(SWITCHING)
        self.assertIn("up to date", freshness(key(), now, Replay("p", True, moat(SWITCHING))))
        self.assertIn("another request", freshness(key(), now, Replay("p", False, moat(SWITCHING))))
        self.assertIn(f"keep company: {BRAND}", freshness(key(), now, Replay("p", True, moat(BRAND))))
        for played in (None, Replay("", None, moat(SWITCHING))):
            self.assertTrue(freshness(key(), now, played).startswith("unknown"))


class TestRunner(unittest.TestCase):
    def setUp(self):
        app_log = logging.getLogger("finance_agent")  # the runner silences it for the whole process
        self.addCleanup(app_log.setLevel, app_log.level)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.baseline = Path(folder.name) / "moats.json"

    def _run(self, *reports, answered=None, stored=PROOF, played=None, keys=None, args=()):
        """One labelled filing per report; `stored` is the text of its one chunk, or the error the database raises."""
        chunk = FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="narrative", item="Item 1", content=str(stored))
        filing = {"side_effect": stored} if isinstance(stored, Exception) else {"return_value": [chunk]}
        with patch.object(runner, "load_labels", return_value=keys or [key() for _ in reports]), \
                patch.object(runner, "saved_moat", side_effect=reports), \
                patch("evals.filing_quotes.load_filing_chunks", **filing), \
                patch.object(runner, "kept_reply", return_value=answered), \
                patch.object(runner, "replay", return_value=played) as self.replayed, \
                patch.object(runner.baseline, "BASELINE", self.baseline), \
                patch("sys.argv", ["run", *args]), patch("builtins.print") as shown:
            code = runner.main()
        return code, "\n".join(str(call.args[0]) for call in shown.call_args_list)

    def test_wrong_missed_and_dropped_moats_are_named(self):
        answered = reply(primary=BRAND, secondary=[SWITCHING, COST])
        code, text = self._run(moat(BRAND), answered=answered, played=Replay(PROOF, True, moat(BRAND)))
        self.assertEqual(code, 0)
        self.replayed.assert_called_once_with("ACME", 2025, answered)
        self.assertIn("its moats are up to date", text)
        self.assertIn(f"wrong: company, {BRAND} (why)", text)
        self.assertIn(f"MISSED: company, {SWITCHING}, {DROPPED}", text)
        self.assertIn(f"dropped by our checks: company, {COST} (the key does not support it)", text)
        self.assertNotIn(f"dropped by our checks: company, {BRAND}", text)
        self.assertIn(f"{NOT_SCORED}: company, {SCALE} (not reported)", text)
        self.assertNotIn("LABEL PROBLEM", text)
        self.assertNotIn("not yet checked", text)

    def test_company_and_segment_moats_of_all_filings_are_added_up_apart(self):
        filing = key(label("Cloud", SWITCHING, SUPPORTED))
        _, text = self._run(moat(SWITCHING), moat(BRAND, segments=[("Cloud", SWITCHING)]), keys=[filing, filing])
        company, segments = text.split("Company moats")[1].split("Segment moats")
        self.assertIn("1 of 2 reported moats are right", company)
        self.assertIn("1 of 2 supported moats were found", company)
        self.assertIn("1 of 1 reported moats are right", segments)
        self.assertIn("1 of 2 supported moats were found", segments)
        self.assertIn("2 filing(s), 12 labels, 4 of them supported", text)

    def test_a_label_the_user_has_not_checked_and_one_whose_quote_moved_are_told(self):
        filing = key()
        unchecked = replace(filing, labels=(replace(filing.labels[0], user_checked=False), *filing.labels[1:]))
        _, text = self._run(moat(), stored="Another text.", keys=[unchecked])
        self.assertIn("1 label(s) not yet checked by the user", text)
        self.assertIn("LABEL PROBLEM ACME FY2025", text)

    def test_without_the_database_the_scores_stand_and_the_rest_is_unknown(self):
        code, text = self._run(moat(SWITCHING), answered=reply(primary=SWITCHING), stored=OperationalError("s", {}, Exception()))
        self.assertEqual((code, self.replayed.call_count), (0, 0))
        self.assertIn("unknown whether its moats are out of date", text)
        self.assertIn("1 of 1 supported moats were found", text)
        self.assertNotIn("LABEL PROBLEM", text)

    def test_a_filing_the_strategist_gave_no_answer_on_is_not_scored(self):
        for report in (None, moat(llm_status="failed")):
            code, text = self._run(report)
            self.assertEqual(code, 1)
            self.assertIn("not scored", text)
            self.assertNotIn("recall", text)
        _, text = self._run(None, moat(SWITCHING))
        self.assertIn("1 filing(s), 5 labels", text)

    def test_a_saved_baseline_names_what_a_later_run_changed(self):
        def run(kept, *args):
            return self._run(moat(kept), answered=reply(primary=kept), played=Replay(PROOF, True, moat(kept)), args=args)
        code, text = run(BRAND, "--save-baseline")
        self.assertEqual((code, self.baseline.exists()), (0, True), text)
        self.assertIn("no change", run(BRAND)[1])
        _, text = run(SWITCHING)
        for part in (f"BETTER ACME FY2025, company, {SWITCHING}: missed -> right",
                     f"BETTER ACME FY2025, company, {BRAND}: wrong -> rightly left alone",
                     "company: reported moats that are right: 0 of 1 -> 1 of 1"):
            self.assertIn(part, text)

    def test_only_a_result_proven_to_be_todays_can_be_a_baseline(self):
        today = Replay(PROOF, True, moat(BRAND))
        filing = key()
        unchecked = replace(filing, labels=(replace(filing.labels[0], user_checked=False), *filing.labels[1:]))
        for report, played, more, why in (
                (moat(BRAND), replace(today, same_request=False), {}, "not proven to be what today's Strategist gives"),
                (moat(BRAND), replace(today, same_request=None), {}, "not proven"),
                (moat(SWITCHING), today, {}, "not proven"),
                (moat(BRAND), today, {"stored": "Another text."}, "a quote is not in chunk"),
                (moat(BRAND), today, {"keys": [unchecked]}, "not checked by the user")):
            code, text = self._run(report, answered=reply(primary=BRAND), played=played, args=["--save-baseline"], **more)
            self.assertEqual((code, self.baseline.exists()), (1, False))
            self.assertIn(why, text.split("Baseline NOT saved:")[1])

    def test_a_report_on_another_year_is_not_the_labelled_filing(self):
        report = type("Report", (), {"fiscal_year": 2024, "outputs": {"business_moat": moat(BRAND)}})
        with patch.object(runner, "load_report", return_value=report):
            self.assertIsNone(runner.saved_moat(key()))


if __name__ == "__main__":
    unittest.main()
