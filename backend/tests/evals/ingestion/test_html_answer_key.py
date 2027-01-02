"""The answer key read from an original 10-K HTML is parsed once and cached on disk."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.ingestion import html_answer_key as module


class AnswerKeyCacheTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.html = self.dir / "exco-20311231.htm"
        self.html.write_text("<html><body>Item 1. Business</body></html>")
        patchers = [
            patch.object(module, "CACHE_DIR", self.dir / "cache"),
            patch.object(module, "read_sections", side_effect=lambda path: ["sections"]),
            patch.object(module, "read_statements", side_effect=lambda path: {"income": "statement"}),
            patch.object(module, "read_tables", side_effect=lambda path: ["tables"]),
        ]
        self.mocks = [p.start() for p in patchers]
        for p in patchers:
            self.addCleanup(p.stop)

    def parse_count(self) -> int:
        return sum(mock.call_count for mock in self.mocks[1:])

    def test_the_key_holds_the_three_readers_results(self):
        key = module.read_answer_key(self.html)

        self.assertEqual((key.sections, key.statements, key.tables), (["sections"], {"income": "statement"}, ["tables"]))

    def test_a_second_read_comes_from_the_cache(self):
        module.read_answer_key(self.html)
        module.read_answer_key(self.html)

        self.assertEqual(self.parse_count(), 3)

    def test_a_changed_html_is_parsed_again(self):
        module.read_answer_key(self.html)
        self.html.write_text("<html><body>Item 1A. Risk Factors</body></html>")
        module.read_answer_key(self.html)

        self.assertEqual(self.parse_count(), 6)

    def test_a_changed_reader_is_parsed_again(self):
        module.read_answer_key(self.html)
        with patch.object(module, "_readers_source", return_value=b"reader code changed"):
            module.read_answer_key(self.html)

        self.assertEqual(self.parse_count(), 6)


if __name__ == "__main__":
    unittest.main()
