"""The tagged-fact store tables (app/models.py): facts and linkbase arcs belong to a document and die with it."""

import unittest

from app.models import Document, FilingFact, FilingLineName, FilingLinkbaseArc


def _foreign_key(model, column):
    (key,) = model.__table__.c[column].foreign_keys
    return key.target_fullname, key.ondelete


class FactStoreSchemaTests(unittest.TestCase):
    def test_facts_are_deleted_with_their_document_and_outlive_a_deleted_chunk(self):
        self.assertEqual(_foreign_key(FilingFact, "document_id"), ("documents.id", "CASCADE"))
        self.assertEqual(_foreign_key(FilingFact, "chunk_id"), ("document_chunks.id", "SET NULL"))
        self.assertTrue(FilingFact.__table__.c.chunk_id.nullable)

    def test_a_fact_keeps_its_context_value_and_place(self):
        columns = set(FilingFact.__table__.c.keys())
        self.assertTrue({"concept", "period_start", "period_end", "dimensions", "unit", "value", "decimals", "scale",
                         "negated", "hidden", "nil", "unreadable", "table_index", "row_label", "text"} <= columns)

    def test_named_lines_are_deleted_with_their_document(self):
        self.assertEqual(_foreign_key(FilingLineName, "document_id"), ("documents.id", "CASCADE"))
        self.assertTrue(Document.line_names.property.passive_deletes)

    def test_arcs_are_deleted_with_their_document(self):
        self.assertEqual(_foreign_key(FilingLinkbaseArc, "document_id"), ("documents.id", "CASCADE"))
        self.assertTrue({"kind", "role", "parent_concept", "child_concept", "order", "weight",
                         "preferred_label"} <= set(FilingLinkbaseArc.__table__.c.keys()))

    def test_the_document_holds_its_accession_and_lets_the_database_delete_its_facts(self):
        self.assertIn("accession", Document.__table__.c.keys())
        self.assertTrue(Document.facts.property.passive_deletes)
        self.assertTrue(Document.linkbase_arcs.property.passive_deletes)
        self.assertIn("accession", Document(ticker="X", company_name="X", fiscal_year=2025,
                                            source_filename="x.htm").to_dict())


if __name__ == "__main__":
    unittest.main()
