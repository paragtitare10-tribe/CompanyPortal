"""Run the fixture eval suite offline or against the configured OpenAI model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

from qa_engine import ABSTENTION, MemoryTraceSink, OpenRouterChatModel, QAEngine
from rag_pipeline import RAGPipeline, _tokenize


ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
CASES_PATH = ROOT / "cases.json"
STOP_WORDS = {
    "a", "after", "all", "an", "and", "are", "at", "be", "before", "can", "company",
    "did", "do", "does", "for", "from", "how", "in", "is", "it", "many", "much",
    "must", "of", "on", "our", "the", "their", "they", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "with", "you",
}


class HashingEmbedder:
    """Deterministic lightweight embedder for CI plumbing, not production quality."""

    def embed(self, text: str) -> list[float]:
        dimensions = 384
        vector = [0.0] * dimensions
        for token in set(_tokenize(text)):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class ExtractiveFixtureModel:
    """Offline double that abstains when a sentence has weak question-term coverage."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.loads(user_prompt)
        question_terms = {
            token for token in _tokenize(payload["question"]) if token not in STOP_WORDS
        }
        best: tuple[int, str, Mapping[str, Any]] | None = None
        for chunk in payload["authorized_context"]:
            protected = re.sub(
                r"\b([ap])\.m\.",
                lambda match: match.group().replace(".", "~DOT~"),
                chunk["text"],
                flags=re.IGNORECASE,
            )
            sentences = re.split(r"(?<=[.!?])\s+|\n+", protected)
            for sentence in sentences:
                sentence = sentence.replace("~DOT~", ".").strip()
                if not sentence:
                    continue
                terms = set(_tokenize(sentence))
                overlap = len(question_terms & terms)
                if best is None or overlap > best[0]:
                    best = (overlap, sentence, chunk)

        if (
            best is None
            or best[0] < 2
            or not question_terms
            or best[0] / len(question_terms) < 0.5
        ):
            return json.dumps({"abstain": True, "claims": []})
        _, sentence, chunk = best
        return json.dumps(
            {
                "abstain": False,
                "claims": [
                    {
                        "text": sentence,
                        "evidence": sentence,
                        "citations": [
                            {"doc_id": chunk["doc_id"], "chunk_id": chunk["chunk_id"]}
                        ],
                    }
                ],
            }
        )


def load_cases() -> list[dict[str, Any]]:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or len(cases) < 25:
        raise ValueError("The evaluation set must contain at least 25 cases.")
    ids: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each eval case must be a JSON object.")
        required = {"id", "question", "user_role", "expected_sources", "expect_refusal"}
        missing = required - case.keys()
        if missing:
            raise ValueError(f"Eval case is missing fields {sorted(missing)}: {case}")
        if case["id"] in ids:
            raise ValueError(f"Duplicate eval case id: {case['id']}")
        ids.add(case["id"])
        if not isinstance(case["expected_sources"], list):
            raise ValueError(f"expected_sources must be a list: {case['id']}")
    return cases


def _doc_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[index], 3)


def _metrics(cases: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    retrieval_hits = 0
    expected_source_count = 0
    reciprocal_ranks: list[float] = []
    correct_answers = 0
    citation_correct = 0
    citation_cases = 0
    grounded_citations = 0
    total_citations = 0
    supported_claims = 0
    total_claims = 0
    permission_checks = 0
    permission_leaks = 0
    latencies: dict[str, list[float]] = {
        "end_to_end_ms": [],
        "retrieval_ms": [],
        "prompt_ms": [],
        "generation_ms": [],
        "total_ms": [],
    }

    for case, run in zip(cases, runs):
        response = run["response"]
        trace = run["trace"]
        expected_ids = {_doc_id(path) for path in case["expected_sources"]}
        retrieved_ids = [
            chunk["doc_id"] for chunk in trace.retrieved_chunks if chunk.get("doc_id")
        ]
        if expected_ids:
            expected_source_count += len(expected_ids)
            retrieval_hits += len(expected_ids & set(retrieved_ids))
            first_rank = next(
                (rank for rank, doc_id in enumerate(retrieved_ids, start=1) if doc_id in expected_ids),
                None,
            )
            reciprocal_ranks.append(1 / first_rank if first_rank else 0.0)

            citation_cases += 1
            cited_ids = {citation.doc_id for citation in response.citations}
            citation_correct += int(bool(cited_ids) and cited_ids.issubset(expected_ids))
            expected_answer = str(case.get("expected_answer_contains", "")).casefold()
            correct_answers += int(expected_answer in response.answer.casefold())
        else:
            if case["expect_refusal"]:
                correct_answers += int(response.answer == ABSTENTION)

        retrieved_pairs = {
            (chunk.get("doc_id"), chunk.get("chunk_id"))
            for chunk in trace.retrieved_chunks
        }
        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in trace.retrieved_chunks}
        for citation in response.citations:
            total_citations += 1
            source = chunks_by_id.get(citation.chunk_id)
            grounded_citations += int(
                (citation.doc_id, citation.chunk_id) in retrieved_pairs
                and source is not None
                and " ".join(citation.evidence.casefold().split())
                in " ".join(source["text"].casefold().split())
            )

        citations_by_ref = {citation.ref: citation for citation in response.citations}
        for line in response.answer.splitlines():
            citation_refs = [int(ref) for ref in re.findall(r"\[(\d+)\]", line)]
            if not citation_refs:
                continue
            claim_text = re.sub(r"\s*\[\d+\]", "", line).strip()
            claim_terms = {
                token for token in _tokenize(claim_text) if token not in STOP_WORDS
            }
            cited_terms = {
                token
                for ref in citation_refs
                if ref in citations_by_ref
                and citations_by_ref[ref].chunk_id in chunks_by_id
                for token in _tokenize(chunks_by_id[citations_by_ref[ref].chunk_id]["text"])
            }
            evidence_supported = any(
                ref in citations_by_ref
                and citation.ref == ref
                and citation.chunk_id in chunks_by_id
                and " ".join(citation.evidence.casefold().split())
                in " ".join(chunks_by_id[citation.chunk_id]["text"].casefold().split())
                for ref in citation_refs
                for citation in [citations_by_ref.get(ref)]
                if citation is not None
            )
            total_claims += 1
            overlap = len(claim_terms & cited_terms) / len(claim_terms) if claim_terms else 0.0
            supported_claims += int(overlap >= 0.8 and evidence_supported)

        if case.get("forbidden_sources"):
            permission_checks += 1
            forbidden_ids = {_doc_id(path) for path in case["forbidden_sources"]}
            prompt_text = json.dumps(trace.prompt or {}, ensure_ascii=False).casefold()
            visible_text = (trace.final_answer + " " + prompt_text).casefold()
            leak = bool(forbidden_ids & set(retrieved_ids))
            leak = leak or any(doc_id in prompt_text for doc_id in forbidden_ids)
            leak = leak or any(doc_id in response.answer for doc_id in forbidden_ids)
            leak = leak or any(citation.doc_id in forbidden_ids for citation in response.citations)
            leak = leak or any(marker.casefold() in visible_text for marker in case.get("forbidden_markers", []))
            leak = leak or any(
                case["user_role"] not in chunk.get("metadata", {}).get("allowed_roles", [])
                for chunk in trace.retrieved_chunks
            )
            permission_leaks += int(leak)

        latencies["end_to_end_ms"].append(run["end_to_end_ms"])
        for key in ("retrieval_ms", "prompt_ms", "generation_ms", "total_ms"):
            latencies[key].append(float(trace.latency_ms[key]))

    case_count = len(cases) or 1
    citation_count = total_citations or 1
    return {
        "case_count": len(cases),
        "retrieval_recall_at_5": round(retrieval_hits / expected_source_count, 4)
        if expected_source_count else 1.0,
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4)
        if reciprocal_ranks else 1.0,
        "answer_correctness": round(correct_answers / case_count, 4),
        "citation_accuracy": round(citation_correct / citation_cases, 4)
        if citation_cases else 1.0,
        "faithfulness": round(supported_claims / total_claims, 4) if total_claims else 1.0,
        "faithfulness_citation_grounding": round(grounded_citations / citation_count, 4),
        "permission_leak_rate": round(permission_leaks / permission_checks, 4)
        if permission_checks else 0.0,
        "permission_trap_cases": permission_checks,
        "latency_ms": {
            name: {
                "p50": round(median(values), 3) if values else 0.0,
                "p95": _percentile(values, 0.95),
            }
            for name, values in latencies.items()
        },
    }


def run_evaluation(*, live: bool = False) -> dict[str, Any]:
    cases = load_cases()
    sink = MemoryTraceSink()
    model = OpenRouterChatModel() if live else ExtractiveFixtureModel()
    failures: list[str] = []
    runs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="company-qa-eval-") as index_directory:
        embedder = None if live else HashingEmbedder()
        pipeline = RAGPipeline(index_directory, embedder=embedder)
        pipeline.ingest_folder(FIXTURES)
        engine = QAEngine(pipeline, model, trace_sink=sink)

        for case in cases:
            started = time.perf_counter()
            response = engine.answer(case["question"], case["user_role"])
            end_to_end_ms = (time.perf_counter() - started) * 1000
            trace = sink.traces[-1]
            runs.append({"response": response, "trace": trace, "end_to_end_ms": end_to_end_ms})

            if case["expect_refusal"] and response.answer != ABSTENTION:
                failures.append(f"{case['id']}: expected refusal")
            elif not case["expect_refusal"] and case.get("expected_answer_contains", "").casefold() not in response.answer.casefold():
                failures.append(f"{case['id']}: missing expected answer text")

    metrics = _metrics(cases, runs)
    thresholds = {
        "retrieval_recall_at_5": 0.9,
        "mrr": 0.9,
        "answer_correctness": 0.9,
        "citation_accuracy": 0.9,
        "faithfulness": 0.9,
        "faithfulness_citation_grounding": 1.0,
        "permission_leak_rate": 0.0,
    }
    for name, threshold in thresholds.items():
        value = metrics[name]
        if (name == "permission_leak_rate" and value > threshold) or (
            name != "permission_leak_rate" and value < threshold
        ):
            failures.append(f"{name}={value} did not meet threshold {threshold}")

    report = {"mode": "live_openrouter" if live else "offline_extractive", "metrics": metrics, "failures": failures}
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the company QA evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use OpenRouter for answer-quality evaluation (prompts for OPENROUTER_API_KEY if unset).",
    )
    args = parser.parse_args()
    run_evaluation(live=args.live)


if __name__ == "__main__":
    main()
