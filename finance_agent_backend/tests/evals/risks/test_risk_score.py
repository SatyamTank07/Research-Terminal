"""The risk scorer on a made-up company: what counts as right, duplicate, generic and missed, where a missed risk was lost,
and when a saved report is out of date."""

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
from app.agents.specialized.business_strategist import FilingChunk
from app.agents.specialized.risk_analyst import RiskAuditOutput, RiskItem
from app.agents.specialized.supervisor.context import FilingCatalogError
from evals.filing_quotes import LabelQuote
from evals.grounding.replies import Reply
from evals.risks import run as runner
from evals.risks import trace
from evals.risks.labels import ACCEPTABLE, NOT_WORTH_LISTING, TOP, FilingLabels, RiskLabel
from evals.risks.matches import Match, load_matches, unmatched
from evals.risks.play import NotPaid, Played
from evals.risks.score import DUPLICATE, FEW, GENERIC, NO_LABEL, RIGHT, describe_scores, grade, too_few
from evals.risks.trace import (
    NOT_GIVEN,
    NOT_PROPOSED,
    OTHER,
    REMOVED,
    SAME,
    SETTING,
    UNKNOWN,
    Replay,
    Replies,
    Request,
    freshness,
    kept_replies,
    replay,
    risk_texts,
    where_lost,
)

PROOF = "One customer buys a third of everything that we make."
LABELLED = {"Customers": TOP, "Supply": TOP, "Rivals": TOP, "Patents": TOP, "Debt": TOP, "Launches": TOP,
            "Lawsuit": ACCEPTABLE, "Economy": NOT_WORTH_LISTING}


def label(name, *quotes, **more):
    group = LABELLED[name]
    rank = list(LABELLED).index(name) + 1 if group == TOP else None
    return RiskLabel(name, group, "this", "that", quotes or (LabelQuote("c1", "Item 1A", PROOF),), "why", True, rank,
                     **{"debatable": name == "Launches", **more})


KEY = FilingLabels("ACME", 2025, tuple(label(name) for name in LABELLED))


def text(title):
    return title, f"{title} may hurt."


def matched(titles):
    """Each risk title names its label, up to a number: 'Supply 2' belongs to Supply, 'Weather' to no label."""
    return {text(t): Match(*text(t), t.split()[0] if t.split()[0] in LABELLED else None, "why", True) for t in titles}


def audit(*titles, threat="R1", proposed=None):
    risks = [RiskItem(risk_id=f"R{n}", risk_category="Operational", risk_title=t, risk_summary=text(t)[1], likelihood="High",
                      impact="High", severity="Severe") for n, t in enumerate(titles, start=1)]
    made = RiskAuditOutput(ticker="ACME", fiscal_year=2025, identified_risks=risks, primary_threat_risk_id=threat)
    made.data_quality.risks_proposed = len(titles) if proposed is None else proposed
    return made


def reply(*titles, first=True, quote=PROOF, **rating):
    answer = {"identified_risks": [{"risk_id": f"R{n}", "risk_title": t, "risk_summary": text(t)[1], "likelihood": "High",
                                    "impact": "High", "evidence": [{"chunk_id": "c1", "quote": quote}], **rating}
                                   for n, t in enumerate(titles, start=1)]}
    answer.update({"primary_threat_risk_id": "R1"} if first else {})
    return Reply(json.dumps(answer), answer)


def scored(*titles, threat="R1"):
    return grade(KEY, audit(*titles, threat=threat), matched(titles))


class TestGrades(unittest.TestCase):
    def test_every_reported_risk_gets_one_outcome(self):
        score = scored("Customers", "Lawsuit", "Customers 2", "Economy", "Economy 2", "Weather", "Launches")
        self.assertEqual([r.outcome for r in score.results], [RIGHT, RIGHT, DUPLICATE, GENERIC, GENERIC, NO_LABEL, RIGHT])

    def test_recall_counts_firm_top_labels_only(self):
        score = scored("Customers", "Supply", "Lawsuit")
        self.assertEqual([l.name for l in score.found], ["Customers", "Supply"])
        self.assertEqual([l.name for l in score.missed], ["Rivals", "Patents", "Debt"])
        self.assertEqual([(l.name, held) for l, held in score.debatable], [("Launches", False)])

    def test_the_main_threat_is_one_of_the_first_three(self):
        titles = ("Rivals", "Patents", "Economy", "Weather", "Lawsuit")
        told = {f"R{n}": scored(*titles, threat=f"R{n}").main_threat_is_right for n in range(1, 6)}
        self.assertEqual(told, {"R1": True, "R2": False, "R3": False, "R4": None, "R5": False})
        self.assertIsNone(scored(*titles, threat=None).main_threat_is_right)

    def test_scores_show_their_counts_both_ways(self):
        told = "\n".join(describe_scores([scored("Customers", "Customers 2", "Economy", "Weather"), scored("Supply", "Weather")]))
        for part in ("2 of 10 top risks are in the report (20%)", "counted as wrong: 2 of 6", "left out: 2 of 4",
                     "2 right, 1 duplicate, 1 generic, 2 with no label", "2 of 2 reports"):
            self.assertIn(part, told)

    def test_a_main_threat_nobody_can_judge_is_told(self):
        told = describe_scores([scored("Customers"), scored("Weather"), scored("Customers", threat=None)])[-1]
        self.assertIn("1 of 1 reports (100%), 2 not judged", told)

    def test_a_report_without_risks_found_nothing(self):
        self.assertIn("0 of 5 top risks are in the report (0%)", describe_scores([scored()])[0])

    def test_few_labels_are_no_reliable_score(self):
        self.assertIn("2 filing(s) with 10 top labels", too_few([scored("Supply")] * 2))
        self.assertIsNone(too_few([scored("Supply")] * (FEW // 5)))


class TestMatches(unittest.TestCase):
    def _load(self, *risks, year=2025):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "matches.json"
            path.write_text(json.dumps([{"ticker": "ACME", "fiscal_year": year, "risks": list(risks)}]), encoding="utf-8")
            return load_matches([KEY], path)["ACME FY2025"]

    def _raw(self, **more):
        return {"title": "A", "summary": "B", "label": "Supply", "reason": "why", "user_checked": False, **more}

    def test_a_match_holds_for_the_very_same_words_only(self):
        held = self._load(self._raw(), self._raw(title="C", label=None))
        self.assertEqual(held[("A", "B")].label, "Supply")
        self.assertEqual(unmatched([("A", "B"), ("A", "b"), ("C", "B")], held), [("A", "b")])

    def test_a_bad_file_is_refused(self):
        for why, risks in (("no label 'Weather'", [self._raw(label="Weather")]), ("matched twice", [self._raw()] * 2),
                           ("needs a title", [self._raw(reason="")]), ("true or false", [self._raw(user_checked="no")]),
                           ("no label 'Weather'", [self._raw(could_be=["Weather"])]),
                           ("another answer", [self._raw(could_be=["Supply"])])):
            with self.assertRaisesRegex(ValueError, why):
                self._load(*risks)
        with self.assertRaisesRegex(ValueError, "has no labels"):
            self._load(year=2024)

    def test_an_unsure_match_names_its_other_answers(self):
        held = self._load(self._raw(could_be=["Debt", None]), self._raw(title="C"))
        self.assertEqual([m.unsure for m in held.values()], [True, False])

    def test_the_matches_in_git_fit_the_key_in_git(self):
        filings = runner.load_labels()
        self.assertTrue(all(load_matches(filings)[filing.name] for filing in filings))

    def test_no_file_means_nothing_is_matched(self):
        self.assertEqual(load_matches([KEY], Path("nowhere.json")), {"ACME FY2025": {}})


class TestKeptReplies(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def _keep(self, *replies):
        for kept in replies:
            path = self.folder / f"{len(list(self.folder.iterdir()))}.json"
            path.write_text(json.dumps({"choices": [{"message": {"content": kept.text}}]}))

    def test_first_reply_and_repair_are_known_by_the_risks_they_share_with_the_report(self):
        (self.folder / "embedding.json").write_text('{"data": []}')
        self._keep(reply("Another company's risk"), reply("Customers", "Economy"), reply("Supply", first=False))
        found = kept_replies(audit("Customers", "Supply", proposed=3), self.folder)
        self.assertEqual(found.proposals(), [text("Customers"), text("Economy"), text("Supply")])
        self.assertTrue(found.complete)

    def test_a_missing_or_ambiguous_reply_is_told(self):
        report = audit("Customers", "Supply", proposed=2)
        self._keep(reply("Customers"))
        self.assertFalse(kept_replies(report, self.folder).complete)  # Supply came from a reply that is gone
        self.assertFalse(kept_replies(audit("Customers", proposed=2), self.folder).complete)  # a repair added nothing kept
        self.assertFalse(kept_replies(audit("Customers", "Supply", proposed=1), self.folder).complete)  # whatever the count says
        self._keep(reply("Customers", "Rivals"))
        self.assertIsNone(kept_replies(report, self.folder).judge)

    def test_a_repair_call_the_report_tells_of_is_not_forgotten(self):
        report = audit("Customers")
        report.data_quality.notes.append("Coverage repair pass proposed no usable risks; uncited quantified disclosures remain.")
        self._keep(reply("Customers"))
        self.assertFalse(kept_replies(report, self.folder).complete)

    def test_proposals_our_code_cannot_read_are_counted(self):
        answer = json.loads(reply("Customers").text)
        answer["identified_risks"].append({"risk_title": "Supply"})
        self._keep(Reply(json.dumps(answer), answer))
        found = kept_replies(audit("Customers", proposed=2), self.folder)
        self.assertEqual((found.complete, found.malformed), (True, 1))


def played(*titles, prompt=PROOF, likeness=SAME, removed=None, repair=None, threat="R1"):
    return Replay(audit(*titles, threat=threat), Request(prompt, likeness), repair, removed or {})


class TestWhereLost(unittest.TestCase):
    def _lost(self, report, replies, again, *quotes, more_matched=()):
        known = matched([*(t for t, _ in replies.proposals()), *more_matched])
        return where_lost(label("Supply", *quotes), report, known, replies, again)

    def test_proposed_and_removed_says_what_our_code_did(self):
        replies = Replies(reply("Customers", "Supply"), None, True)
        again = played("Customers", removed={text("Supply"): "cut it at the limit on the number of risks"})
        self.assertEqual(self._lost(audit("Customers"), replies, again),
                         f"{REMOVED} cut it at the limit on the number of risks ('Supply')")
        for unproven in (None, played("Rivals", removed=again.removed), played("Customers")):
            self.assertIn("how is unknown", self._lost(audit("Customers"), replies, unproven))

    def test_not_proposed_with_and_without_the_proof(self):
        replies = Replies(reply("Customers"), None, True)
        other = LabelQuote("c2", "Item 3", "A court case about our only plant is pending.")
        size = LabelQuote("c3", "Item 7", "We spent ten million dollars on supplies.", decisive=False)
        proof = LabelQuote("c1", "Item 1A", PROOF)
        for likeness in (SAME, SETTING):
            self.assertEqual(self._lost(audit("Customers"), replies, played("Customers", likeness=likeness)), NOT_PROPOSED)
        self.assertEqual(self._lost(audit("Customers"), replies, played("Customers"), proof, other, size),
                         f"{NOT_PROPOSED} (1 of its 2 deciding quotes)")
        self.assertEqual(self._lost(audit("Customers"), replies, played("Customers", prompt=size.quote), other, size),
                         f"{NOT_GIVEN}: it stands in Item 3")

    def test_the_repair_call_can_hold_the_proof_too(self):
        replies = Replies(reply("Customers"), reply("Customers", first=False), True)
        for likeness, told in ((SETTING, NOT_PROPOSED), (OTHER, UNKNOWN), (None, UNKNOWN)):
            again = played("Customers", prompt="Another text.", repair=Request(PROOF, likeness))
            self.assertTrue(self._lost(audit("Customers"), replies, again).startswith(told), likeness)

    def test_an_unsure_match_leaves_its_other_label_open(self):
        known = {text("Rivals"): replace(matched(["Rivals"])[text("Rivals")], could_be=("Supply",))}
        found = where_lost(label("Supply"), audit("Rivals"), known, Replies(reply("Rivals"), None, True), played("Rivals"))
        self.assertEqual(found, f"{UNKNOWN}: the unsure match of 'Rivals' could be this risk; if it is not: {NOT_PROPOSED}")

    def test_nothing_is_guessed(self):
        whole = Replies(reply("Customers"), None, True)
        report = audit("Customers")
        unread = where_lost(label("Supply"), report, matched(["Customers"]), Replies(reply("Customers", "Weather"), None, True),
                            played("Customers"))
        self.assertIn("is not matched yet", unread)
        for found in (unread, self._lost(report, replace(whole, complete=False), played("Customers")),
                      self._lost(report, replace(whole, malformed=1), played("Customers")),
                      self._lost(report, whole, None), self._lost(report, whole, played("Customers", likeness=OTHER)),
                      self._lost(report, whole, played("Customers", likeness=None))):
            self.assertTrue(found.startswith(UNKNOWN), found)


class TestFreshness(unittest.TestCase):
    def _told(self, again, repair=None, complete=True):
        return freshness(KEY, audit("Customers"), Replies(reply("Customers"), repair, complete), again)

    def test_a_changed_setting_is_no_changed_request_or_result(self):
        self.assertIn("up to date", self._told(played("Customers")))
        setting = replace(played("Customers"), judge=Request(PROOF, SETTING, "no length limit, JSON mode"))
        self.assertTrue(self._told(setting).startswith("SETTING CHANGED SINCE, and only that"))
        self.assertIn("first call: no length limit, JSON mode", self._told(setting))
        self.assertIn("sends another request", self._told(played("Customers", likeness=OTHER)))
        for changed in (played("Rivals"), played("Customers", threat=None)):
            self.assertIn("make another list", self._told(changed))

    def test_the_repair_call_counts_too(self):
        repair, same = reply("Supply", first=False), Request(PROOF, SAME)
        self.assertIn("up to date", self._told(played("Customers", repair=same), repair))
        self.assertIn("in the repair call", self._told(played("Customers", repair=Request(PROOF, OTHER)), repair))
        self.assertIn("no longer makes a repair call", self._told(played("Customers"), repair))
        self.assertIn("now makes a repair call", self._told(played("Customers", repair=Request(PROOF, None))))

    def test_what_cannot_be_proven_is_unknown(self):
        for again, complete in ((None, True), (played("Customers", likeness=None), True), (played("Customers"), False)):
            self.assertTrue(self._told(again, complete=complete).startswith("unknown"))


class TestReplay(unittest.TestCase):
    """Today's real Risk Analyst on a stored Item 1A of one chunk, with the model's answers taken from the kept replies."""

    LOCATE = "app.agents.specialized.risk_analyst.context.locate_section_chunks"

    def _play(self, replies, content=PROOF, sent=None, years=(2025,)):
        """`sent` stands for the gateway: it gets each call's settings and returns a reply text or raises. `self.sent` holds
        what was asked: the prompt and the settings."""
        self.sent = []
        chunk = NarrativeChunkResult(chunk_id="c1", document_id="d", ticker="ACME", fiscal_year=2025, chunk_index=1,
                                     content=content, breadcrumb="b", item="Item 1A", score=1.0)

        def located(ticker, year, item="Item 1A"):
            return ([chunk], "item_label") if (item, year) == ("Item 1A", 2025) else ([], "not_found")

        def refuse(**_):
            raise self._refused(402)

        def noted(_model, prompt, **settings):
            self.sent.append((prompt, settings))
            return (sent or refuse)(**settings)

        with patch(self.LOCATE, side_effect=located), \
                patch("app.agents.specialized.risk_analyst.agent_risk_analyst.complete_json",
                      side_effect=noted), \
                patch.object(trace, "complete_once", side_effect=noted):
            return replay("ACME", 2025, years, replies)

    def _refused(self, status):
        response = httpx2.Response(status, request=httpx2.Request("POST", "http://gateway"))
        return APIStatusError("refused", response=response, body=None)

    def test_the_request_is_the_same_has_another_setting_or_is_another_one(self):
        kept = reply("Customers")

        def without_limit(max_tokens=None, json_mode=None, **_):
            if max_tokens is None and json_mode:
                return kept.text
            raise self._refused(402)

        def broken(**_):
            raise self._refused(500)
        for sent, likeness in ((lambda **_: kept.text, SAME), (without_limit, SETTING), (None, OTHER), (broken, None)):
            again = self._play(Replies(kept, None, True), sent=sent)
            self.assertEqual(again.judge.likeness, likeness)
            self.assertIn(PROOF, again.judge.prompt)
            self.assertEqual(risk_texts(again.audit), [text("Customers")])  # the kept reply is played in any case
        self.assertEqual(self._play(Replies(kept, None, True), sent=without_limit).judge.setting, "no length limit, JSON mode")

    def test_an_earlier_setting_is_asked_with_the_very_same_words(self):
        content = f"{PROOF} We lost 40% of our revenue when that customer left us for a while last year."
        kept = Replies(reply("Customers"), reply("Supply", first=False), True)
        again = self._play(kept, content)
        system = trace.RiskAnalystAgent().get_system_prompt()
        judge, repair = self.sent[:3], self.sent[3:]
        self.assertEqual([(p, s.get("system_prompt")) for p, s in judge], [(again.judge.prompt, system)] * 3)
        self.assertEqual([(p, s.get("system_prompt")) for p, s in repair], [(again.repair.prompt, None)] * 3)
        for asked in (judge, repair):
            self.assertEqual([(s.get("max_tokens"), s.get("json_mode")) for _, s in asked], [(4000, None), (None, True), (None, False)])

        def plain_text(max_tokens=None, json_mode=None, system_prompt=None, **_):
            if max_tokens is None and json_mode is False and system_prompt is None:
                return kept.repair.text
            raise self._refused(402)
        again = self._play(kept, content, sent=plain_text)
        self.assertEqual((again.repair.likeness, again.repair.setting), (SETTING, "no length limit, plain text"))

    def test_the_prior_year_is_looked_for_among_the_stored_years(self):
        self.assertIn("Prior-year (FY2023)", " ".join(
            self._play(Replies(reply("Customers"), None, True), years=(2025, 2023)).audit.data_quality.notes))

    def test_what_became_of_each_proposal(self):
        names = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india"]
        first = reply(*names, "alpha plants", "false")
        first.answer["identified_risks"][-1]["evidence"][0]["quote"] = "Words that the filing does not hold anywhere."
        first.answer["identified_risks"][8].update(likelihood="Low", impact="Low")
        again = self._play(Replies(Reply(json.dumps(first.answer), first.answer), None, True))
        self.assertEqual(len(again.audit.identified_risks), 8)
        self.assertEqual(again.removed, {
            text("india"): "cut it at the limit on the number of risks",
            text("alpha plants"): "merged it into 'alpha'",
            text("false"): "dropped it, because none of its quotes is in the text they were checked against"})

    def test_what_became_of_a_repair_proposal(self):
        content = f"{PROOF} We lost 40% of our revenue when that customer left us for a while last year."
        kept = Replies(reply("Customers"), reply("Supply", first=False, quote="Words that the filing does not hold anywhere."), True)
        self.assertEqual(list(self._play(kept, content).removed), [text("Supply")])

    def test_the_repair_reply_is_played_too(self):
        content = f"{PROOF} We lost 40% of our revenue when that customer left us for a while last year."
        figure = "We lost 40% of our revenue when that customer left us"
        first, repair = reply("Customers"), reply("Supply", first=False, quote=figure)
        again = self._play(Replies(first, repair, True), content)
        self.assertEqual(sorted(risk_texts(again.audit)), [text("Customers"), text("Supply")])
        self.assertEqual(again.repair.likeness, OTHER)
        self.assertIn("40%", again.repair.prompt)
        alone = self._play(Replies(first, None, True), content)
        self.assertEqual((alone.repair.likeness, risk_texts(alone.audit)), (None, [text("Customers")]))

    def test_nothing_can_be_sent(self):
        with patch.object(trace, "KeptPosts") as posts:
            self._play(Replies(reply("Customers"), None, True))
        posts.assert_called_once_with(pay=False)


class TestRunner(unittest.TestCase):
    def setUp(self):
        app_log = logging.getLogger("finance_agent")  # the runner silences it for the whole process
        self.addCleanup(app_log.setLevel, app_log.level)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.baseline = Path(folder.name) / "risks.json"

    def _run(self, *reports, replies=Replies(None, None, False), again=None, stored=PROOF, key=KEY, known=None,
             years=lambda _: [2025, 2024], today=None, args=()):
        """`stored` is the text of the filing's one chunk, or the error the database raises. `today` is today's result, when
        its replies are kept; else `reports` are the saved ones."""
        chunk = FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="narrative", item="Item 1A", content=str(stored))
        filing = {"side_effect": stored} if isinstance(stored, Exception) else {"return_value": [chunk]}
        titles = [t for report in (*reports, today) if report for t, _ in risk_texts(report)] + [t for t, _ in replies.proposals()]
        with patch.object(runner, "load_labels", return_value=[key] * (len(reports) or 1)), \
                patch.object(runner, "play_kept", side_effect=[Played(today, replies)] if today else NotPaid("not kept")), \
                patch.object(runner.baseline, "BASELINE", self.baseline), \
                patch.object(runner, "load_matches", return_value={key.name: matched(titles) if known is None else known}), \
                patch.object(runner, "saved_risks", side_effect=reports), \
                patch("evals.filing_quotes.load_filing_chunks", **filing), \
                patch.object(runner, "load_filing_catalog", side_effect=years), \
                patch.object(runner, "kept_replies", return_value=replies), \
                patch.object(runner, "replay", return_value=again) as self.replayed, \
                patch("sys.argv", ["run", *args]), patch("builtins.print") as shown:
            code = runner.main()
        return code, "\n".join(str(call.args[0]) for call in shown.call_args_list)

    def test_every_missed_generic_and_duplicate_risk_is_named(self):
        replies = Replies(reply("Customers", "Economy", "Patents"), reply("Customers 2", "Weather", first=False), True)
        report = audit("Customers", "Customers 2", "Economy", "Weather")
        again = Replay(report, Request(PROOF, SAME), Request("", SAME),
                       {text("Patents"): "cut it at the limit on the number of risks"})
        code, told = self._run(report, replies=replies, again=again)
        self.assertEqual(code, 0)
        self.replayed.assert_called_once_with("ACME", 2025, [2025, 2024], replies)
        for part in ("THE SAVED REPORT, not kept", "its risks are up to date", "RIGHT: R1 'Customers' -> Customers (top 1), from the first call",
                     "DUPLICATE: R2 'Customers 2' -> Customers (top 1), from the repair call",
                     "GENERIC: R3 'Economy' -> Economy (not worth listing)", "NO LABEL: R4 'Weather' -> no label",
                     f"MISSED: Supply (top 2)\n      {NOT_PROPOSED}", f"MISSED: Patents (top 4)\n      {REMOVED} cut it",
                     "debatable, not in recall: Launches (top 6, debatable), not reported",
                     "proposed, not in the report: 'Patents' -> Patents; our code cut it", "a trial, not a reliable score",
                     "main threat: R1 'Customers' -> Customers (top 1): yes"):
            self.assertIn(part, told)
        self.assertNotIn("LABEL PROBLEM", told)
        self.assertNotIn("not yet checked", told)

    def test_todays_result_is_scored_when_its_replies_are_kept(self):
        code, told = self._run(today=audit("Customers", "Economy"))
        self.assertEqual(code, 0)
        self.assertIn("scored: today's Risk Analyst", told)
        self.assertNotIn("SAVED REPORT", told)
        self.assertIn("1 of 5 top risks are in the report", told)

    def test_a_saved_baseline_names_what_a_later_run_changed(self):
        code, told = self._run(today=audit("Customers", "Economy", "Weather", "Lawsuit"), args=["--save-baseline"])
        self.assertEqual((code, self.baseline.exists()), (0, True), told)
        self.assertIn("no change", self._run(today=audit("Customers", "Economy", "Weather", "Lawsuit"))[1])
        _, told = self._run(today=audit("Supply", "Supply 2", "Patents", threat="R3"))
        for part in ("WORSE ACME FY2025, top risk Customers: in the report -> missed",
                     "BETTER ACME FY2025, top risk Supply: missed -> in the report",
                     "BETTER ACME FY2025, reported Economy: generic -> not there",
                     "WORSE ACME FY2025, reported Supply: not there -> duplicate",
                     "WORSE ACME FY2025, main threat: a top label -> not a top label",
                     "CHANGED ACME FY2025, reported 'Weather': no label -> not there",
                     "CHANGED ACME FY2025, reported Lawsuit: right -> not there",
                     "top risks that are in the report: 1 of 5 -> 2 of 5"):
            self.assertIn(part, told)

    def test_a_baseline_is_refused_when_a_result_is_not_final(self):
        today, known = audit("Customers"), matched(["Customers"])
        unchecked = {text("Customers"): replace(known[text("Customers")], user_checked=False)}
        for reports, more, why in (((today,), {}, "today's Risk Analyst cannot be replayed, not kept"),
                                   ((), {"today": today, "known": unchecked}, "not checked by the user"),
                                   ((), {"today": today, "stored": "Another text."}, "a quote is not in chunk")):
            code, told = self._run(*reports, args=["--save-baseline"], **more)
            self.assertEqual((code, self.baseline.exists()), (1, False))
            self.assertIn(why, told.split("Baseline NOT saved:")[1])

    def test_a_changed_report_asks_for_new_matches_and_is_not_scored(self):
        code, told = self._run(audit("Customers", "Supply"), known=matched(["Customers"]))
        self.assertEqual(code, 1)
        self.assertIn('TO MATCH {"title": "Supply", "summary": "Supply may hurt."}', told)
        self.assertNotIn("recall", told)

    def test_filings_are_added_up(self):
        _, told = self._run(audit("Customers"), audit("Supply", "Economy"))
        self.assertIn("2 of 10 top risks are in the report", told.split("all filings")[1])

    def test_open_checks_and_moved_quotes_are_told(self):
        key = replace(KEY, labels=(replace(KEY.labels[0], user_checked=False), *KEY.labels[1:]))
        known = {text("Supply"): replace(matched(["Supply"])[text("Supply")], user_checked=False, could_be=("Debt", None))}
        _, told = self._run(audit("Supply"), key=key, known=known, stored="Another text.")
        for part in ("1 label(s) not yet checked", "1 match(es) not yet checked by the user", "1 match(es) marked unsure", "UNSURE MATCH (or Debt, no label)",
                     "LABEL PROBLEM ACME FY2025, Customers"):
            self.assertIn(part, told)

    def test_without_the_database_the_scores_stand_and_the_rest_is_unknown(self):
        replies = Replies(reply("Customers"), None, True)
        code, told = self._run(audit("Customers"), replies=replies, stored=OperationalError("s", {}, Exception()))
        self.assertEqual((code, self.replayed.call_count), (0, 0))
        for part in ("unknown whether its risks are out of date", "1 of 5 top risks", f"{UNKNOWN}: not proposed"):
            self.assertIn(part, told)

    def test_only_a_missing_result_is_not_scored(self):
        nothing_to_read = audit()
        nothing_to_read.data_quality.coverage_mode = "not_provided"
        for report, why in ((None, "no saved risk result"), (nothing_to_read, "the 10-K gives no risk factors")):
            code, told = self._run(report)
            self.assertEqual(code, 1)
            self.assertIn(f"not scored: {why}", told)
        code, told = self._run(audit(threat=None))  # every risk was dropped: the worst result, not a missing one
        self.assertEqual(code, 0)
        self.assertIn("0 of 5 top risks are in the report (0%)", told)

    def test_without_a_first_reply_or_a_catalog_nothing_is_replayed(self):
        whole = Replies(reply("Customers"), None, True)
        for replies, years in ((Replies(None, None, False), lambda _: [2025]), (whole, FilingCatalogError("none")),
                               (whole, OperationalError("s", {}, Exception()))):
            code, told = self._run(audit("Customers"), replies=replies, years=years)
            self.assertEqual((code, self.replayed.call_count), (0, 0))
            self.assertIn("unknown whether its risks are out of date", told)
            self.assertEqual("proposed, not in the report: unknown" in told, not replies.complete)

    def test_an_unmatched_proposal_can_be_copied(self):
        _, told = self._run(audit("Customers"), replies=Replies(reply("Customers", "Supply"), None, True), known=matched(["Customers"]))
        self.assertIn('-> TO MATCH {"title": "Supply", "summary": "Supply may hurt."}', told)

    def test_a_main_threat_our_code_replaced_is_told(self):
        report = audit("Economy")
        report.data_quality.notes.append("Primary threat re-pointed to R1: the model's choice did not survive verification.")
        self.assertIn("the report's note: Primary threat re-pointed to R1", self._run(report)[1])

    def test_a_report_on_another_year_is_not_the_labelled_filing(self):
        held = audit("Customers")
        for year, found in ((2024, None), (2025, held)):
            report = type("Report", (), {"fiscal_year": year, "outputs": {"risk_audit": held}})
            with patch.object(runner, "load_report", return_value=report):
                self.assertIs(runner.saved_risks(KEY), found)


if __name__ == "__main__":
    unittest.main()
