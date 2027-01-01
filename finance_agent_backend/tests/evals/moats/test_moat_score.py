"""The moat scorer on a made-up company: what counts as right, wrong and missed, where a missed moat was lost, and when a
saved report is out of date."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlalchemy.exc import OperationalError

from app.agents.shared.filing.narrative_search import NarrativeChunkResult
from app.agents.specialized.business_strategist import BusinessStrategistAgent, FilingChunk, SegmentMoat, StrategyEvidence
from evals.moats import run as runner
from evals.moats.labels import COMPANY, DEBATABLE, NOT_SUPPORTED, SUPPORTED, TYPES, FilingLabels, LabelQuote, MoatLabel
from evals.moats.score import LEFT_ALONE, MISSED, NOT_JUDGED, NOT_SCORED, RIGHT, WRONG, Score, grade, proposed_moats, reported_moats, score
from evals.moats.trace import DROPPED, NOT_GIVEN, NOT_PROPOSED, UNKNOWN, Replay, Reply, freshness, kept_reply, replay, where_lost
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


def moat(primary="None", secondary=(), segments=(), notes=()):
    made = mock_moat().model_copy(deep=True, update={
        "economic_moat_type": primary, "secondary_moat_types": list(secondary), "business_summary": "Acme runs a cloud.",
        "segment_specific_moats": [SegmentMoat(segment_name=n, moat_type=t, moat_rationale="r") for n, t in segments]})
    made.data_quality.notes.extend(notes)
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
        found = outcomes(grade(key(), reported_moats(moat(BRAND, [SCALE]), key())))
        self.assertEqual(found, {(COMPANY, BRAND): WRONG, (COMPANY, SCALE): NOT_SCORED, (COMPANY, SWITCHING): MISSED,
                                 (COMPANY, NETWORK): LEFT_ALONE, (COMPANY, COST): LEFT_ALONE})

    def test_an_unreported_debatable_moat_is_not_a_miss(self):
        self.assertEqual(outcomes(grade(key(), []))[(COMPANY, SCALE)], NOT_SCORED)

    def test_a_segment_moat_must_match_segment_and_type(self):
        filing = key(label("Cloud", SWITCHING, SUPPORTED))
        report = moat(segments=[("CLOUD segment", SWITCHING), ("Cloud", COST), ("Retail", SWITCHING), ("Cloud Storage", SWITCHING)])
        found = outcomes(grade(filing, reported_moats(report, filing)))
        self.assertEqual(found[("Cloud", SWITCHING)], RIGHT)
        self.assertEqual(found[("Cloud", COST)], WRONG)
        self.assertEqual(found[("Retail", SWITCHING)], WRONG)
        self.assertEqual(found[("Cloud Storage", SWITCHING)], NOT_JUDGED)

    def test_a_segment_moat_does_not_count_for_the_company(self):
        report = moat(segments=[("Cloud", SWITCHING)])
        self.assertEqual(outcomes(grade(key(), reported_moats(report, key())))[(COMPANY, SWITCHING)], MISSED)

    def test_each_reported_moat_carries_its_own_quotes(self):
        report = moat(BRAND, [COST])
        report.evidence = [StrategyEvidence(claim="primary_moat", subject=BRAND, chunk_id="c", quote="first"),
                           StrategyEvidence(claim="secondary_moat", subject=COST, chunk_id="c", quote="second"),
                           StrategyEvidence(claim="competitive_threat", subject=COST, chunk_id="c", quote="third")]
        self.assertEqual([c.quotes for c in reported_moats(report, key())], [("first",), ("second",)])

    def test_a_malformed_reply_gives_only_what_it_names(self):
        raw = {"primary_moat": "Brand", "secondary_moats": {"type": "brand power", "evidence": {"quote": "q"}},
               "segment_moats": [{"type": SWITCHING}, None, {"type": "None", "segment_name": "Cloud"}]}
        found = proposed_moats(raw, key())
        self.assertEqual([(c.scope, c.moat, c.quotes) for c in found],
                         [(COMPANY, BRAND, ("q",)), ("unnamed segment", SWITCHING, ())])


class TestTotals(unittest.TestCase):
    def test_counts(self):
        filing = key(label("Cloud", SWITCHING, SUPPORTED), label("Cloud", COST, NOT_SUPPORTED))
        claims = reported_moats(moat(SWITCHING, [BRAND], [("Retail", COST), ("Elsewhere", COST)]), filing)
        results = grade(filing, claims)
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


class TestWhereLost(unittest.TestCase):
    def _lost(self, answered, played, *quotes, report=None):
        return where_lost(label(COMPANY, SWITCHING, SUPPORTED, *quotes), key(), report or moat(), answered, played)

    def _played(self, prompt, same=True):
        return Replay(prompt, same, moat())

    def test_proposed_and_dropped_names_our_note(self):
        note = f"Secondary moat '{SWITCHING}' dropped: no verified filing quote."
        found = self._lost(reply(secondary=[SWITCHING]), None, report=moat(notes=[note, "Another note."]))
        self.assertEqual(found, f"{DROPPED}: {note}")

    def test_proposed_for_a_segment_only_is_not_proposed_for_the_company(self):
        self.assertEqual(self._lost(reply(segments=[("Cloud", SWITCHING)]), self._played(f"x. {PROOF} y")), NOT_PROPOSED)

    def test_the_proof_was_given_or_not(self):
        self.assertTrue(self._lost(reply(primary=BRAND), self._played("Other text.")).startswith(NOT_GIVEN))
        half = self._lost(reply(primary=BRAND), self._played(PROOF), PROOF, "Renewing costs far less than leaving us.")
        self.assertTrue(half.startswith(UNKNOWN) and "only part of the proof" in half)

    def test_nothing_is_guessed(self):
        self.assertTrue(self._lost(None, self._played(PROOF)).startswith(UNKNOWN))
        self.assertTrue(self._lost(reply(primary=BRAND), None).startswith(UNKNOWN))
        self.assertTrue(self._lost(reply(primary=BRAND), self._played(PROOF, same=False)).startswith(UNKNOWN))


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

    def _play(self, kept, model):
        item1 = NarrativeChunkResult(chunk_id="c1", document_id="d", ticker="ACME", fiscal_year=2025, chunk_index=1,
                                     content=PROOF, breadcrumb="b", item="Item 1", score=1.0)
        filing = [FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="narrative", item="Item 1", content=PROOF)]
        with patch(f"{self.CONTEXT}.locate_section_chunks", return_value=([item1], "item_label")), \
                patch(f"{self.CONTEXT}.load_filing_chunks", return_value=filing), \
                patch.object(BusinessStrategistAgent, "_run_judgement_llm", **model):
            return replay("ACME", 2025, kept)

    def test_the_same_request_gets_the_kept_reply(self):
        kept = reply(primary=SWITCHING)
        played = self._play(kept, {"return_value": kept.text})
        self.assertTrue(played.same_request)
        self.assertIn(PROOF, played.prompt)
        self.assertEqual(played.moat.business_summary, "Acme runs a cloud.")

    def test_a_refused_request_is_another_request_and_the_kept_reply_still_plays(self):
        played = self._play(reply(primary=SWITCHING), {"side_effect": RuntimeError("402")})
        self.assertFalse(played.same_request)
        self.assertEqual(played.moat.business_summary, "Acme runs a cloud.")

    def test_out_of_date_when_the_request_or_the_kept_moats_differ(self):
        now = moat(SWITCHING)
        self.assertTrue(freshness(key(), now, Replay("p", True, moat(SWITCHING))).startswith("up to date"))
        self.assertIn("another request", freshness(key(), now, Replay("p", False, moat(SWITCHING))))
        self.assertIn(f"keep company: {BRAND}", freshness(key(), now, Replay("p", True, moat(BRAND))))
        self.assertTrue(freshness(key(), now, None).startswith("unknown"))


class TestRunner(unittest.TestCase):
    def _run(self, report, answered, chunk_text=lambda _: PROOF, played=None):
        with patch.object(runner, "load_labels", return_value=[key()]), \
                patch.object(runner, "saved_moat", return_value=report), \
                patch.object(runner, "filing_text", return_value=chunk_text), \
                patch.object(runner, "kept_reply", return_value=answered), \
                patch.object(runner, "replay", return_value=played) as played_again, \
                patch("sys.argv", ["run"]), patch("builtins.print") as shown:
            code = runner.main()
        return code, "\n".join(str(call.args[0]) for call in shown.call_args_list), played_again.call_count

    def test_wrong_missed_and_dropped_moats_are_named(self):
        code, text, _ = self._run(moat(BRAND), reply(primary=BRAND, secondary=[SWITCHING, COST]),
                                  played=Replay(PROOF, True, moat(BRAND)))
        self.assertEqual(code, 0)
        self.assertIn(f"wrong: company, {BRAND} (why)", text)
        self.assertIn(f"MISSED: company, {SWITCHING}, {DROPPED}", text)
        self.assertIn(f"dropped by our checks: company, {COST} (the key does not support it)", text)
        self.assertIn(f"{NOT_SCORED}: company, {SCALE} (not reported)", text)
        self.assertIn("Too few to judge", text)

    def test_without_the_database_the_scores_stand_and_the_rest_is_unknown(self):
        def down(_):
            raise OperationalError("select", {}, Exception("down"))
        code, text, replays = self._run(moat(SWITCHING), reply(primary=SWITCHING), chunk_text=down)
        self.assertEqual((code, replays), (0, 0))
        self.assertIn("unknown whether it is out of date", text)
        self.assertIn("1 of 1 supported moats were found", text)

    def test_a_company_without_a_saved_result_is_not_scored(self):
        code, text, _ = self._run(None, None)
        self.assertEqual(code, 1)
        self.assertIn("not scored", text)
        self.assertNotIn("recall", text)

    def test_a_report_on_another_year_is_not_the_labelled_filing(self):
        report = type("Report", (), {"fiscal_year": 2024, "outputs": {"business_moat": moat(BRAND)}})
        with patch.object(runner, "load_report", return_value=report):
            self.assertIsNone(runner.saved_moat(key()))


if __name__ == "__main__":
    unittest.main()
