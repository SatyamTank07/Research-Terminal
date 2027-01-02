"""The risk answer key: what a label file must hold, and that the one in git holds it."""

import json
import tempfile
import unittest
from pathlib import Path

from app.agents.specialized.business_strategist import FilingChunk
from evals.risks.labels import ACCEPTABLE, NOT_WORTH_LISTING, TOP, load_labels, misplaced_quotes

QUOTE = {"chunk_id": "c1", "item": "Item 1A", "quote": "One customer buys a third of everything we make."}


def label(name, group=TOP, rank=None, **more):
    return {"name": name, "group": group, "rank": rank, "covers": "this", "does_not_cover": "that", "size": None,
            "quotes": [QUOTE], "reason": "why", "user_checked": True, **more}


def filing(*extra, top=5):
    return {"ticker": "ACME", "fiscal_year": 2025, "labels": [*(label(f"top {n}", rank=n) for n in range(1, top + 1)), *extra]}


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
        self.assertTrue(load_labels())

    def test_a_valid_file_is_read(self):
        held, = self._load(filing(label("other", ACCEPTABLE, debatable=True, debatable_why="size unknown"),
                                  label("generic", NOT_WORTH_LISTING)))
        self.assertEqual((held.name, len(held.labels)), ("ACME FY2025", 7))
        self.assertTrue(held.label("other").debatable)
        self.assertIsNone(held.label("unheard of"))

    def test_five_to_eight_top_labels_are_ranked_in_order(self):
        for count in (4, 9):
            self._refused("not 5 to 8", filing(top=count))
        self._refused("not ranked", filing(label("again", rank=5)))
        self._refused("not ranked", filing(label("unranked")))
        self._refused("only a top label", filing(label("other", ACCEPTABLE, rank=6)))

    def test_names_and_groups_are_plain(self):
        self._refused("two labels have one name", filing(label("top 1", ACCEPTABLE)))
        self._refused("unknown group", filing(label("other", "medium")))
        self._refused("labelled twice", filing(), filing())

    def test_debatable_says_why_and_is_never_generic(self):
        self._refused("says why", filing(label("other", ACCEPTABLE, debatable=True)))
        self._refused("says why", filing(label("other", NOT_WORTH_LISTING, debatable=True, debatable_why="so")))

    def test_every_label_has_borders_and_a_quote_long_enough_to_be_found(self):
        self._refused("its borders", filing(label("other", ACCEPTABLE, covers=" ")))
        self._refused("needs a quote", filing(label("other", ACCEPTABLE, quotes=[])))
        self._refused("needs a quote", filing(label("other", ACCEPTABLE, quotes=[{**QUOTE, "quote": "one customer"}])))
        self._refused("needs a decisive quote", filing(label("other", ACCEPTABLE, quotes=[{**QUOTE, "decisive": False}])))
        self._refused("shows a size", filing(label("other", ACCEPTABLE, quotes=[QUOTE, {**QUOTE, "item": "Item 7"}])))

    def test_the_user_check_is_a_plain_yes_or_no(self):
        self._refused("true or false", filing(label("other", ACCEPTABLE, user_checked="false")))

    def test_a_quote_that_left_its_chunk_is_named(self):
        def stored(item="Item 1A", content="Yes. One customer buys\na third of everything we make. So."):
            return [FilingChunk(chunk_id="c1", chunk_index=1, chunk_type="narrative", item=item, content=content)]
        held, = self._load(filing())
        self.assertEqual(misplaced_quotes(held, stored()), [])
        for wrong in (stored(item="Item 7"), stored(content="Something else."), []):
            self.assertEqual(len(misplaced_quotes(held, wrong)), 5)


if __name__ == "__main__":
    unittest.main()
