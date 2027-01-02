"""Ingestion pipeline: a filing replaces only its own earlier ingestion, never another filing of the same year."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.models import Document
from app.services.ingestion.pipeline import FilingConflictError, SECIngestionPipeline

HEADER = """
<ix:header><ix:hidden>
<ix:nonNumeric name="dei:DocumentType" contextRef="c-1">10-K</ix:nonNumeric>
<ix:nonNumeric name="dei:DocumentFiscalYearFocus" contextRef="c-1">2031</ix:nonNumeric>
<ix:nonNumeric name="dei:DocumentPeriodEndDate" contextRef="c-1">December 31, 2031</ix:nonNumeric>
<ix:nonNumeric name="dei:TradingSymbol" contextRef="c-1">EXCO</ix:nonNumeric>
<ix:nonNumeric name="dei:EntityRegistrantName" contextRef="c-1">Example Holdings, Inc.</ix:nonNumeric>
</ix:hidden></ix:header>
"""
BODY = "<div>Item 1. Business</div><div>" + "Example Holdings sells widgets to customers around the world. " * 5 + "</div>"


class ReplaceOwnFilingOnlyTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.path = os.path.join(self.tmpdir, "exco-20311231.htm")
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(f"<html><body>{HEADER}{BODY}</body></html>")
        patcher = patch("app.services.ingestion.pipeline.SECBatchEmbedder")
        self.embedder = patcher.start().return_value
        self.embedder.embed_texts.side_effect = lambda texts, **_: [[0.0] * 1536 for _ in texts]
        self.addCleanup(patcher.stop)

    def run_with_stored(self, stored):
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = stored
        return db, SECIngestionPipeline(db).run(self.path)

    def test_the_same_file_ingested_again_replaces_its_earlier_ingestion(self):
        earlier = MagicMock(id=7, source_filename="exco-20311231.htm")
        db, result = self.run_with_stored(earlier)

        db.delete.assert_called_once_with(earlier)
        self.assertEqual((result["status"], result["fiscal_year"]), ("success", 2031))

    def test_another_file_of_the_same_year_is_refused_and_the_stored_one_kept(self):
        other = MagicMock(id=7, source_filename="exco-20301231.htm")
        with self.assertRaises(FilingConflictError) as refused:
            self.run_with_stored(other)

        message = str(refused.exception)
        self.assertIn("exco-20311231.htm", message)
        self.assertIn("exco-20301231.htm", message)
        self.assertIn("FY2031", message)
        self.embedder.embed_texts.assert_not_called()

    def test_refused_before_anything_is_deleted(self):
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = MagicMock(id=7, source_filename="other.htm")
        with self.assertRaises(FilingConflictError):
            SECIngestionPipeline(db).run(self.path)

        db.delete.assert_not_called()
        db.commit.assert_not_called()

    def test_a_new_year_is_stored(self):
        db, result = self.run_with_stored(None)

        db.delete.assert_not_called()
        db.commit.assert_called_once()
        self.assertEqual(result["status"], "success")

    def test_the_ticker_the_caller_knows_replaces_the_printed_one(self):
        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = None
        self.assertEqual(SECIngestionPipeline(db).run(self.path, ticker="NEWX")["ticker"], "NEWX")
        [document] = [call.args[0] for call in db.add.call_args_list if isinstance(call.args[0], Document)]
        self.assertEqual(document.ticker, "NEWX")

    def test_the_document_records_how_its_items_were_located(self):
        db, result = self.run_with_stored(None)

        document = db.add.call_args_list[0].args[0]
        self.assertEqual(document.sections_located_by, "headings")
        self.assertEqual(result["sections_located_by"], "headings")


if __name__ == "__main__":
    unittest.main()
