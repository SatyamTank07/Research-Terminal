"""The moat answer key: what a label file must hold, and that the one in git holds it."""

import json
import tempfile
import unittest
from pathlib import Path

from app.agents.specialized.business_strategist import FilingChunk
from evals.moats.labels import COMPANY, NOT_SUPPORTED, TYPES, load_labels, misplaced_quotes

QUOTE = {"chunk_id": "c1", "item": "Item 1", "quote": "Customers stay because moving their data takes years."}


def label(scope=COMPANY, moat=TYPES[0], verdict=NOT_SUPPORTED, quotes=(QUOTE,)):
    return {"scope": scope, "moat": moat, "verdict": verdict, "quotes": list(quotes), "reason": "why", "user_checked": True}


def filing(*extra, company=None):
    return {"ticker": "ACME", "fiscal_year": 2025, "segments": ["Cloud"],
            "labels": [*(company or [label(moat=moat) for moat in TYPES]), *extra]}


class TestLabels(unittest.TestCase):
    def _load(self, *filings):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.json"
            path.write_text(json.dumps(filings), encoding="utf-8")
            return load_labels(path)

    def _refused(self, why, *filings):
        with self.assertRaisesRegex(ValueError, why):
            self._load(*filings)

    def test_the_key_in_git_is_valid(self):
        for held in load_labels():
            self.assertEqual(len([l for l in held.labels if l.scope == COMPANY]), 5, held.name)

    def test_a_valid_file_is_read(self):
        held, = self._load(filing(label(scope="Cloud")))
        self.assertEqual((held.name, len(held.labels), held.labels[-1].scope), ("ACME FY2025", 6, "Cloud"))

    def test_every_type_is_judged_once_for_the_company(self):
        self._refused("one label for each", filing(company=[label(moat=moat) for moat in TYPES[1:]]))
        self._refused("labelled twice", filing(label(scope="Cloud"), label(scope="Cloud")))
        self._refused("labelled twice", filing(), filing())

    def test_unknown_words_are_refused(self):
        self._refused("unknown segment", filing(label(scope="Retail")))
        self._refused("unknown moat type", filing(label(scope="Cloud", moat="Scale")))
        self._refused("unknown verdict", filing(label(scope="Cloud", verdict="maybe")))

    def test_a_label_needs_a_quote_long_enough_to_be_found(self):
        self._refused("needs a quote", filing(label(scope="Cloud", quotes=())))
        self._refused("needs a quote", filing(label(scope="Cloud", quotes=(QUOTE, {**QUOTE, "quote": "leading brands"}))))
        self._refused("needs a decisive quote", filing(label(scope="Cloud", quotes=({**QUOTE, "decisive": False},))))

    def test_the_user_check_is_a_plain_yes_or_no(self):
        self._refused("user_checked", filing({**label(scope="Cloud"), "user_checked": "false"}))

    def test_a_quote_that_left_its_chunk_is_named(self):
        def stored(item="Item 1", content="Yes. Customers stay because\nmoving their data takes years. So."):
            return [FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="narrative", item=item, content=content)]
        held, = self._load(filing())
        self.assertEqual(misplaced_quotes(held, stored()), [])
        for wrong in (stored(item="Item 7"), stored(content="Something else."), []):
            self.assertEqual(len(misplaced_quotes(held, wrong)), 5)


if __name__ == "__main__":
    unittest.main()
