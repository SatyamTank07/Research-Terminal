"""Every field group's table is complete (evals/extraction/<group>/fields.py)."""

import unittest

from evals.extraction.field import FieldKind
from evals.extraction.filing_check import GROUPS


class FieldTableTests(unittest.TestCase):
    def test_every_field_has_a_kind_an_answer_key_and_a_definition(self):
        for group, fields in GROUPS.items():
            for field in fields:
                with self.subTest(group=group, field=field.name):
                    self.assertIsInstance(field.kind, FieldKind)
                    self.assertNotEqual(bool(field.tags), field.recipe is not None, "tags or a recipe, not both")
                    self.assertEqual(len(field.tags), len(set(field.tags)))
                    self.assertTrue(field.definition.strip())

    def test_field_names_are_unique_across_groups(self):
        names = [field.name for fields in GROUPS.values() for field in fields]

        self.assertEqual(len(names), len(set(names)))
