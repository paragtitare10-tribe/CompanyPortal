import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_pipeline import (
    ContentBlock,
    DocumentProcessingError,
    RAGPipeline,
    _chunk_blocks,
    _document_metadata,
    _markdown_blocks,
)


class DocumentMetadataTests(unittest.TestCase):
    def test_missing_access_rules_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "finance.md"
            document.write_text("# Budget\nNumbers", encoding="utf-8")

            metadata = _document_metadata(document)

            self.assertEqual(metadata["sensitivity"], "restricted")
            self.assertEqual(metadata["allowed_roles"], [])
            self.assertEqual(metadata["title"], "finance")
            self.assertIn("last_updated", metadata)

    def test_sidecar_can_grant_explicit_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "travel.md"
            document.write_text("# Travel\nMeals", encoding="utf-8")
            document.with_suffix(".md.meta.json").write_text(
                json.dumps({"allowed_roles": ["finance", "employee"], "department": "People"}),
                encoding="utf-8",
            )

            metadata = _document_metadata(document)

            self.assertEqual(metadata["allowed_roles"], ["employee", "finance"])
            self.assertEqual(metadata["sensitivity"], "internal")
            self.assertEqual(metadata["department"], "People")

    def test_invalid_access_rule_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "travel.md"
            document.write_text("Travel", encoding="utf-8")
            document.with_suffix(".md.meta.json").write_text(
                json.dumps({"allowed_roles": "finance"}),
                encoding="utf-8",
            )

            with self.assertRaises(DocumentProcessingError):
                _document_metadata(document)


class ChunkingTests(unittest.TestCase):
    def test_markdown_table_and_heading_path_stay_together(self):
        blocks = _markdown_blocks(
            "# Travel Policy\n"
            "## Meals\n"
            "Employees may claim approved meals.\n\n"
            "Level | Limit\n"
            "--- | ---\n"
            "Local | 40"
        )
        chunks = _chunk_blocks(
            "doc",
            blocks,
            {
                "title": "Travel Policy",
                "department": "People",
                "sensitivity": "internal",
                "allowed_roles": ["employee"],
                "last_updated": "2026-01-01",
            },
            max_chars=200,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][1]["heading_path"], "Travel Policy > Meals")
        self.assertIn("| Local | 40 |", chunks[0][0])

    def test_oversized_table_is_not_split(self):
        table = ContentBlock("| " + "value " * 20 + "|", is_table=True)
        chunks = _chunk_blocks("doc", [table], {}, max_chars=10)

        self.assertEqual(len(chunks), 1)
        self.assertIn("value", chunks[0][0])


class HybridSearchTests(unittest.TestCase):
    def test_retrieval_never_returns_chunks_for_another_role(self):
        class FakeCollection:
            def __init__(self):
                self.records = {}
                self.last_filter = None

            def get(self, include):
                records = list(self.records.items())
                return {
                    "ids": [chunk_id for chunk_id, _ in records],
                    "documents": [record["document"] for _, record in records],
                    "metadatas": [record["metadata"] for _, record in records],
                }

            def delete(self, where):
                self.records = {
                    chunk_id: record for chunk_id, record in self.records.items()
                    if record["metadata"]["doc_id"] != where["doc_id"]
                }

            def upsert(self, ids, documents, metadatas, embeddings):
                for chunk_id, document, metadata in zip(ids, documents, metadatas):
                    self.records[chunk_id] = {"document": document, "metadata": metadata}

            def query(self, query_embeddings, n_results, where, include):
                self.last_filter = where
                conditions = where.get("$or", [where])
                roles = {
                    condition["allowed_roles"]["$contains"]
                    for condition in conditions
                }
                authorized = [
                    (chunk_id, record) for chunk_id, record in self.records.items()
                    if roles.intersection(record["metadata"]["allowed_roles"])
                ]
                ranked = sorted(
                    authorized,
                    key=lambda item: sum(
                        token in item[1]["document"].casefold()
                        for token in ("budget", "policy")
                    ),
                    reverse=True,
                )[:n_results]
                return {
                    "ids": [[chunk_id for chunk_id, _ in ranked]],
                    "documents": [[record["document"] for _, record in ranked]],
                    "metadatas": [[record["metadata"] for _, record in ranked]],
                    "distances": [[0.0 for _ in ranked]],
                }

        collection = FakeCollection()
        chromadb = types.SimpleNamespace(
            PersistentClient=lambda path: types.SimpleNamespace(
                get_or_create_collection=lambda **kwargs: collection
            )
        )

        class FakeBM25:
            def __init__(self, corpus):
                self.corpus = corpus

            def get_scores(self, query_tokens):
                return [
                    sum(token in document for token in query_tokens)
                    for document in self.corpus
                ]

        rank_bm25 = types.SimpleNamespace(BM25Okapi=FakeBM25)
        fake_embedder = types.SimpleNamespace(embed=lambda text: [0.0])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "documents"
            root.mkdir()
            finance = root / "budget.md"
            finance.write_text("# Budget\nFinance budget policy details.", encoding="utf-8")
            finance.with_suffix(".md.meta.json").write_text(
                json.dumps({"allowed_roles": ["finance"], "department": "Finance"}),
                encoding="utf-8",
            )
            private_default = root / "unclassified.md"
            private_default.write_text("Budget policy for leadership.", encoding="utf-8")

            with patch.dict(sys.modules, {"chromadb": chromadb, "rank_bm25": rank_bm25}):
                pipeline = RAGPipeline(Path(directory) / "index", embedder=fake_embedder)
                pipeline.ingest_folder(root)

                self.assertEqual(pipeline.search("budget policy", ["intern"]), [])
                finance_results = pipeline.search("budget policy", ["finance"])

                self.assertTrue(finance_results)
                self.assertTrue(all(result.metadata["allowed_roles"] == ["finance"] for result in finance_results))
                self.assertTrue(all("Finance budget" in result.text for result in finance_results))
                self.assertEqual(
                    collection.last_filter,
                    {"allowed_roles": {"$contains": "finance"}},
                )

                finance.write_text("", encoding="utf-8")
                pipeline.ingest_folder(root)
                self.assertEqual(pipeline.search("budget policy", ["finance"]), [])


if __name__ == "__main__":
    unittest.main()
