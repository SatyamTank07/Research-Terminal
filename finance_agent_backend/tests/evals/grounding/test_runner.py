"""The runner around the scorer: the draw, the kept day and quotes, what is saved, and the grading sheet."""

import json
import logging
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from app.agents.pipeline import orchestrator
from app.agents.pipeline.grounding import RunGrounding
from app.agents.pipeline.run_state import FinishedRun
from app.agents.specialized.business_strategist.evidence import StrategyEvidence
from app.agents.specialized.valuation_specialist import context as valuation_context
from evals.grounding import produce as producer
from evals.grounding import run as runner
from evals.grounding.companies import DRAWN, KNOWN, OPENED, unseen_companies
from evals.grounding.gateway import KeptPosts
from evals.grounding.grades import _around, add_to_sheet, for_the_user, grade_quotes, kept_quotes, read_sheet, sampled_sentences
from evals.grounding.reports import StoredReport, load_report, save_report
from evals.ingestion.sample import scope_tickers
from tests.lead_synthesizer.report_fixtures import mock_audit, mock_moat, mock_risk
from tests.pipeline.fixtures import make_run_context


def stored(ticker="ACME", prose=None, **outputs) -> StoredReport:
    return StoredReport(ticker, "Acme", 2025, outputs, prose or {}, (), RunGrounding())


class FolderCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)


class TestCompanies(unittest.TestCase):
    def test_no_sealed_opened_or_tuned_on_company_is_unseen(self):
        used = OPENED | set(KNOWN) | scope_tickers("holdout") | scope_tickers("eval") | scope_tickers("dev")
        self.assertEqual(set(unseen_companies()) & used, set())
        self.assertEqual(len(set(DRAWN)), len(DRAWN))
        self.assertGreaterEqual(len(DRAWN), runner.UNSEEN)

    def test_an_incomplete_company_is_replaced_by_the_next_one_drawn(self):
        reports = {"B": stored("B", financial_audit=None)}
        with patch.object(runner, "load_report", reports.get):
            self.assertEqual(runner.pick_unseen(list("ABCDEFG")), (list("ACDEF"), ["B"]))


class TestProduce(FolderCase):
    def test_a_paid_run_keeps_the_day_and_quotes_and_a_dry_run_keeps_nothing(self):
        quotes = {"share_price": 10.0}
        with patch.object(valuation_context, "fetch_market_context", lambda ticker: dict(quotes)):
            with producer.kept_day(False, self.folder):
                valuation_context.fetch_market_context("KO")
            self.assertEqual(list(self.folder.iterdir()), [])
            with producer.kept_day(True, self.folder):
                valuation_context.fetch_market_context("KO")
            quotes["share_price"] = 99.0
            (self.folder / "day.txt").write_text("2026-01-02")
            with producer.kept_day(True, self.folder):
                self.assertEqual(valuation_context.fetch_market_context("KO"), {"share_price": 10.0})
                self.assertEqual(orchestrator.date.today(), date(2026, 1, 2))
        self.assertIs(orchestrator.date, date)

    def test_reports_are_saved_only_when_every_call_got_a_reply(self):
        saved = []
        run = FinishedRun(context=make_run_context(), outputs={})
        with patch.object(producer, "_run", lambda ticker, trace: run), \
                patch.object(producer, "kept_day", lambda pay: tempfile.TemporaryDirectory()), \
                patch.object(producer, "save_report", lambda run: saved.append(run) or run):
            self.assertEqual(producer.produce(["KO"], KeptPosts()), ([run], {}))
            broken = KeptPosts()
            broken.unpaid_reports.add("KO")
            self.assertEqual((producer.produce(["KO"], broken), len(saved)), (([], {"KO": "a call got no reply"}), 1))

    def test_one_failed_company_does_not_cost_the_others_their_report(self):
        run = FinishedRun(context=make_run_context(), outputs={})

        def one(ticker, trace):
            if ticker == "KO":
                raise RuntimeError("no filing")
            return run

        with patch.object(producer, "_run", one), patch.object(producer, "save_report", lambda run: run), \
                patch.object(producer, "kept_day", lambda pay: tempfile.TemporaryDirectory()):
            self.assertEqual(producer.produce(["KO", "LOW"], KeptPosts()), ([run], {"KO": "no filing"}))

    def test_a_saved_report_comes_back_the_same(self):
        run = FinishedRun(context=make_run_context(), outputs={"financial_audit": mock_audit(), "forecast": None},
                          prose_slots={"a": "x"}, notes=("n",), grounding=RunGrounding(citations=3, dead_citations=0))
        report = save_report(run, self.folder)
        self.assertEqual((report.outputs["financial_audit"], report.grounding, report.notes), (mock_audit(), run.grounding, ("n",)))
        self.assertIn("forecast", producer.missing_outputs(report))
        self.assertIsNone(load_report("NONE", self.folder))


class TestRunner(unittest.TestCase):
    def test_a_rerun_that_kept_nothing_scores_nothing_and_saves_no_baseline(self):
        app_logs = logging.getLogger("finance_agent")
        self.addCleanup(app_logs.setLevel, app_logs.level)  # the runner silences it
        argv = ["run", "--rerun", "--save-baseline"]
        with patch("sys.argv", argv), patch.object(runner, "groups", lambda: ({"known": ["KO"]}, [])), \
                patch.object(runner, "run_missing", lambda tickers, pay, rerun: ["KO"]), \
                patch.object(runner, "report_groups") as scored, patch.object(runner, "BASELINE") as baseline:
            self.assertEqual(runner.main(), 1)
        scored.assert_not_called()
        baseline.write_text.assert_not_called()


class TestGradingSheet(FolderCase):
    def _report(self) -> StoredReport:
        moat = mock_moat()
        moat.evidence = [
            StrategyEvidence(claim="primary_moat", subject="High Switching Costs", chunk_id="c", quote="customers rarely leave"),
            StrategyEvidence(claim="customer_concentration", subject="code_screened", chunk_id="c", quote="no customer over 10%"),
            StrategyEvidence(claim="pricing_power", chunk_id="c", quote="we raised  prices"),
        ]
        moat.pricing_power_assessment = 'Filing states: "we raised prices"'
        return stored(business_moat=moat, risk_audit=mock_risk(), prose={"a": "One. Two. Three."})

    def test_a_claim_that_is_only_its_quote_or_was_picked_by_code_needs_no_grade(self):
        quotes = kept_quotes(self._report(), lambda chunk_id: "Before. customers rarely leave us. After.")
        self.assertEqual([q["about"] for q in quotes], ["primary_moat", "risk", "risk", "risk"])
        self.assertEqual(quotes[0]["around"], "Before. customers rarely leave us. After.")

    def test_a_risk_that_only_repeats_its_quote_is_still_a_claim_by_its_title(self):
        risk = mock_risk()
        first = risk.identified_risks[0]
        first.risk_summary = first.evidence[0].quote
        ids = [q["quote"] for q in kept_quotes(stored(risk_audit=risk), lambda chunk_id: "")]
        self.assertIn(first.evidence[0].quote, ids)

    def test_a_quote_with_skipped_words_is_shown_where_it_starts(self):
        text = "x" * 900 + " sales fell in the year because of prices."
        self.assertIn("sales fell in the year", _around("sales fell … because of prices", text))

    def test_grades_survive_a_second_filling_and_missing_ones_are_waiting(self):
        path, quotes = self.folder / "grades.json", kept_quotes(self._report(), lambda chunk_id: "")
        self.assertEqual(add_to_sheet(quotes, sampled_sentences([self._report()], 2), path), 6)
        sheet = json.loads(path.read_text())
        sheet["quotes"][0]["verdict"], sheet["quotes"][1]["verdict"] = "supports", "does not support"
        path.write_text(json.dumps(sheet))
        self.assertEqual(add_to_sheet(quotes, sampled_sentences([self._report()], 2), path), 0)
        grades = grade_quotes(quotes, read_sheet(path))
        self.assertEqual((grades.supports, grades.fails, grades.waiting), (1, 1, 2))

    def test_a_misspelled_verdict_is_an_error_not_a_pass(self):
        quotes = kept_quotes(self._report(), lambda chunk_id: "")
        with self.assertRaises(ValueError):
            grade_quotes(quotes, {"quotes": [{**quotes[0], "verdict": "suports"}], "sentences": []})

    def test_the_user_sees_every_doubt_and_a_sample_of_the_rest(self):
        entries = [{"id": str(n), "verdict": "supports", "user_checked": False} for n in range(50)]
        entries += [{"id": "x", "verdict": "unclear", "user_checked": False}, {"id": "z", "verdict": None, "user_checked": False},
                    {"id": "y", "verdict": "does not support", "user_checked": False},
                    {"id": "seen", "verdict": "unclear", "user_checked": True}]
        picked = for_the_user({"quotes": entries, "sentences": []})
        self.assertEqual(([e["id"] for e in picked[:2]], len(picked)), (["x", "y"], 22))
        self.assertEqual(picked, for_the_user({"quotes": entries, "sentences": []}))


if __name__ == "__main__":
    unittest.main()
