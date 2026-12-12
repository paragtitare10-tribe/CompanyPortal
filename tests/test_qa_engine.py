import json
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.run import load_cases
from qa_engine import (
    ABSTENTION,
    AnswerTrace,
    JsonlTraceSink,
    MemoryTraceSink,
    OpenRouterChatModel,
    QAEngine,
)
from rag_pipeline import SearchResult


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.received_roles = None

    def search_detailed(self, question, user_roles, *, k):
        self.received_roles = user_roles
        return self.results


class FakeModel:
    def __init__(self, output):
        self.output = output
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, json.loads(user_prompt)))
        return self.output


def result(doc_id, chunk_id, roles, text, *, keyword_score=1.5, semantic_score=0.8):
    return SearchResult(
        chunk_id=chunk_id,
        text=text,
        metadata={
            "doc_id": doc_id,
            "title": f"Title {doc_id}",
            "heading_path": "Section",
            "allowed_roles": roles,
            "sensitivity": "internal",
        },
        score=0.03,
        semantic_score=semantic_score,
        keyword_score=keyword_score,
        semantic_rank=1,
        keyword_rank=1,
    )


class QAEngineTests(unittest.TestCase):
    def test_refuses_without_retrieval_and_records_trace(self):
        retriever = FakeRetriever([])
        model = FakeModel("{}")
        traces = MemoryTraceSink()
        engine = QAEngine(retriever, model, trace_sink=traces)

        response = engine.answer("What is not documented?", "intern")

        self.assertEqual(response.answer, ABSTENTION)
        self.assertEqual(response.citations, [])
        self.assertEqual(response.to_dict()["question"], "What is not documented?")
        self.assertEqual(response.to_dict()["user_role"], "intern")
        self.assertFalse(response.to_dict()["grounded"])
        self.assertEqual(response.to_dict()["citations"], [])
        self.assertEqual(len(model.calls), 0)
        self.assertEqual(retriever.received_roles, ["intern"])
        self.assertEqual(len(traces.traces), 1)
        self.assertEqual(traces.traces[0].access_filters, {
            "allowed_roles": {"$contains": "intern"}
        })
        self.assertIsNone(traces.traces[0].prompt)
        self.assertIn("total_ms", traces.traces[0].latency_ms)

    def test_cited_claim_uses_only_authorized_retrieved_chunks(self):
        authorized = result("people-id", "people-chunk", ["intern"], "Interns receive 10 paid leave days.")
        restricted = result("finance-id", "finance-chunk", ["finance"], "Secret revenue is $4.2 million.")
        model = FakeModel(json.dumps({
            "abstain": False,
            "claims": [{
                "text": "Interns receive 10 paid leave days.",
                "evidence": "Interns receive 10 paid leave days.",
                "citations": [{"doc_id": "people-id", "chunk_id": "people-chunk"}],
            }],
        }))
        traces = MemoryTraceSink()
        engine = QAEngine(FakeRetriever([authorized, restricted]), model, trace_sink=traces)

        response = engine.answer("How much leave do interns receive?", "intern")

        self.assertIn("[1]", response.answer)
        self.assertTrue(response.answer.endswith("[1]."))
        self.assertEqual(len(response.citations), 1)
        serialized = response.to_dict()
        self.assertEqual(
            set(serialized),
            {"question", "user_role", "answer", "citations", "grounded", "trace_id"},
        )
        self.assertTrue(serialized["grounded"])
        self.assertEqual(serialized["citations"][0]["ref"], 1)
        self.assertEqual(
            set(serialized["citations"][0]),
            {"ref", "doc_id", "title", "chunk_id", "excerpt"},
        )
        self.assertEqual(serialized["citations"][0]["excerpt"], "Interns receive 10 paid leave days.")
        self.assertEqual(len(model.calls), 1)
        prompt = model.calls[0][1]
        self.assertEqual(len(prompt["authorized_context"]), 1)
        self.assertNotIn("Secret revenue", json.dumps(prompt))
        trace = traces.traces[0]
        self.assertEqual([item["doc_id"] for item in trace.retrieved_chunks], ["people-id"])
        self.assertEqual(trace.retrieved_chunks[0]["keyword_score"], 1.5)
        self.assertEqual(trace.retrieved_chunks[0]["semantic_score"], 0.8)
        self.assertEqual(trace.status, "answered")

    def test_unknown_citation_causes_full_refusal_not_partial_answer(self):
        available = result("people-id", "people-chunk", ["intern"], "Interns receive leave.")
        model = FakeModel(json.dumps({
            "abstain": False,
            "claims": [{
                "text": "The company has an undisclosed benefit.",
                "evidence": "The company has an undisclosed benefit.",
                "citations": [{"doc_id": "made-up", "chunk_id": "missing"}],
            }],
        }))
        traces = MemoryTraceSink()
        engine = QAEngine(FakeRetriever([available]), model, trace_sink=traces)

        response = engine.answer("What is the benefit?", "intern")

        self.assertEqual(response.answer, ABSTENTION)
        self.assertEqual(response.citations, [])
        self.assertEqual(traces.traces[0].status, "invalid_citations_abstained")

    def test_unverifiable_evidence_causes_refusal(self):
        available = result("people-id", "people-chunk", ["intern"], "Interns receive 10 paid leave days.")
        model = FakeModel(json.dumps({
            "abstain": False,
            "claims": [{
                "text": "Interns receive unlimited leave.",
                "evidence": "Interns receive unlimited leave.",
                "citations": [{"doc_id": "people-id", "chunk_id": "people-chunk"}],
            }],
        }))
        traces = MemoryTraceSink()
        engine = QAEngine(FakeRetriever([available]), model, trace_sink=traces)

        response = engine.answer("How much leave do interns receive?", "intern")

        self.assertEqual(response.answer, ABSTENTION)
        self.assertEqual(response.citations, [])
        self.assertEqual(traces.traces[0].status, "invalid_citations_abstained")

    def test_eval_suite_has_answerable_permission_trap_and_unknown_cases(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 25)
        self.assertTrue(any(case.get("forbidden_sources") for case in cases))
        self.assertTrue(any(case["expect_refusal"] and not case.get("forbidden_sources") for case in cases))
        self.assertTrue(any(case["expected_sources"] for case in cases))
        unknown_cases = [
            case for case in cases
            if case["expect_refusal"] and not case.get("forbidden_sources")
        ]
        self.assertGreaterEqual(len(unknown_cases), 10)
        self.assertIn("unknown-intern-stipend", {case["id"] for case in unknown_cases})

    def test_fixture_corpus_has_access_rules_departments_and_multiple_formats(self):
        fixture_root = Path(__file__).resolve().parents[1] / "evals" / "fixtures"
        document_paths = [
            path
            for path in fixture_root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}
        ]

        self.assertGreaterEqual(len(document_paths), 30)
        departments = set()
        sensitivities = set()
        role_sets = set()
        for path in document_paths:
            sidecar = path.with_suffix(path.suffix + ".meta.json")
            self.assertTrue(sidecar.is_file(), f"Missing access metadata for {path}")
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertTrue(metadata.get("allowed_roles"), f"Missing access roles for {path}")
            departments.add(metadata["department"])
            sensitivities.add(metadata["sensitivity"])
            role_sets.add(frozenset(metadata["allowed_roles"]))

        self.assertGreaterEqual(len(departments), 4)
        self.assertTrue({".pdf", ".docx", ".txt", ".md"}.issubset(
            {path.suffix.lower() for path in document_paths}
        ))
        self.assertTrue({"internal", "confidential", "restricted", "public"}.issubset(sensitivities))
        self.assertIn(frozenset({"finance"}), role_sets)
        self.assertIn(frozenset({"executive"}), role_sets)

    def test_jsonl_trace_is_persisted_with_owner_only_permissions(self):
        trace = AnswerTrace(
            trace_id="trace-1",
            question="What is documented?",
            user_role="intern",
            access_filters={"allowed_roles": {"$contains": "intern"}},
            retrieved_chunks=[],
            prompt=None,
            final_answer=ABSTENTION,
            citations=[],
            latency_ms={"retrieval_ms": 1.0, "total_ms": 1.0},
            status="abstained",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traces.jsonl"

            JsonlTraceSink(path).write(trace)

            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["trace_id"], "trace-1")

    def test_openrouter_prompts_for_key_if_environment_key_is_missing(self):
        class FakeOpenAI:
            def __init__(self, *, api_key, base_url):
                self.api_key = api_key
                self.base_url = base_url

        fake_openai_module = types.ModuleType("openai")
        fake_openai_module.OpenAI = FakeOpenAI
        previous_key = os.environ.get("OPENROUTER_API_KEY")
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}),
            patch.dict(sys.modules, {"openai": fake_openai_module}),
            patch("qa_engine.getpass", return_value="user-entered-key") as prompt,
        ):
            model = OpenRouterChatModel()

        prompt.assert_called_once()
        self.assertEqual(model._client.api_key, "user-entered-key")
        self.assertEqual(model._client.base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(os.environ.get("OPENROUTER_API_KEY"), previous_key)


if __name__ == "__main__":
    unittest.main()
