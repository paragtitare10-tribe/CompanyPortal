"""Ingest company documents and retrieve access-controlled hybrid search results.

Each source document can have a neighboring ``<filename>.<extension>.meta.json``
sidecar, for example ``travel.md.meta.json``. Missing access rules fail closed:
the document is marked restricted and is searchable by no role.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}
SENSITIVITIES = {"public", "internal", "confidential", "restricted"}
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "company_documents"
DEFAULT_TOP_K = 5


class DocumentProcessingError(RuntimeError):
    """Raised when a source document or its metadata cannot be processed."""


@dataclass(frozen=True)
class ContentBlock:
    text: str
    heading_level: int | None = None
    is_table: bool = False


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    score: float
    semantic_score: float | None = None
    keyword_score: float | None = None
    semantic_rank: int | None = None
    keyword_rank: int | None = None


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def role_filter_for(user_roles: Sequence[str]) -> dict[str, Any]:
    roles = sorted({role.strip() for role in user_roles if isinstance(role, str) and role.strip()})
    if len(roles) == 1:
        return {"allowed_roles": {"$contains": roles[0]}}
    return {"$or": [{"allowed_roles": {"$contains": role}} for role in roles]}


def _markdown_table(lines: Sequence[str]) -> str:
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def _markdown_blocks(text: str) -> list[ContentBlock]:
    lines = text.splitlines()
    blocks: list[ContentBlock] = []
    paragraph: list[str] = []
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(ContentBlock(" ".join(line.strip() for line in paragraph).strip()))
            paragraph.clear()

    def is_table_separator(line: str) -> bool:
        return bool(re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*", line))

    while index < len(lines):
        line = lines[index]
        heading = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading:
            flush_paragraph()
            blocks.append(ContentBlock(heading.group(2).strip(), len(heading.group(1))))
            index += 1
            continue

        if (
            index + 1 < len(lines)
            and "|" in line
            and is_table_separator(lines[index + 1])
        ):
            flush_paragraph()
            table_lines = [line]
            index += 1
            while index < len(lines) and "|" in lines[index]:
                table_lines.append(lines[index])
                index += 1
            blocks.append(ContentBlock(_markdown_table(table_lines), is_table=True))
            continue

        if not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line)
        index += 1

    flush_paragraph()
    return blocks


def _plain_text_blocks(text: str) -> list[ContentBlock]:
    blocks: list[ContentBlock] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if len(lines) == 1:
            line = lines[0]
            if len(line) <= 100 and (
                line.endswith(":") or (line.isupper() and any(char.isalpha() for char in line))
            ):
                blocks.append(ContentBlock(line.rstrip(":"), 1))
                continue
        blocks.append(ContentBlock(" ".join(lines)))
    return blocks


def _docx_blocks(path: Path) -> list[ContentBlock]:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as error:
        raise RuntimeError("DOCX support requires python-docx; install project requirements.") from error

    document = Document(path)
    blocks: list[ContentBlock] = []
    for element in document.iter_inner_content():
        if isinstance(element, Paragraph):
            text = element.text.strip()
            if not text:
                continue
            style = element.style.name if element.style else ""
            heading_match = re.fullmatch(r"Heading ([1-9])", style)
            if heading_match:
                blocks.append(ContentBlock(text, int(heading_match.group(1))))
            else:
                blocks.append(ContentBlock(text))
        elif isinstance(element, Table):
            rows = [
                [cell.text.strip().replace("\n", "<br>") for cell in row.cells]
                for row in element.rows
            ]
            if rows:
                blocks.append(ContentBlock(_markdown_table(
                    ["| " + " | ".join(row) + " |" for row in rows]
                ), is_table=True))
    return blocks


def _pdf_blocks(path: Path) -> list[ContentBlock]:
    try:
        import fitz
    except ImportError as error:
        raise RuntimeError("PDF support requires PyMuPDF; install project requirements.") from error

    blocks: list[ContentBlock] = []
    with fitz.open(path) as document:
        for page in document:
            elements: list[tuple[float, float, ContentBlock]] = []
            table_boxes: list[tuple[float, float, float, float]] = []
            table_finder = getattr(page, "find_tables", None)
            if table_finder is not None:
                for table in table_finder().tables:
                    rows = table.extract()
                    if rows:
                        normalized_rows = [
                            [str(cell or "").strip().replace("\n", "<br>") for cell in row]
                            for row in rows
                        ]
                        markdown = _markdown_table([
                            "| " + " | ".join(row) + " |" for row in normalized_rows
                        ])
                        elements.append((table.bbox[1], table.bbox[0], ContentBlock(markdown, is_table=True)))
                        table_boxes.append(tuple(table.bbox))

            page_dict = page.get_text("dict")
            text_blocks = [
                block for block in page_dict.get("blocks", [])
                if block.get("type") == 0 and block.get("lines")
            ]
            sizes = [
                span.get("size", 0)
                for block in text_blocks
                for line in block["lines"]
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]
            typical_size = median(sizes) if sizes else 0
            heading_sizes = sorted(set(sizes), reverse=True)

            for block in text_blocks:
                x0, y0, x1, y1 = block["bbox"]
                if any(
                    x0 < tx1 and x1 > tx0 and y0 < ty1 and y1 > ty0
                    for tx0, ty0, tx1, ty1 in table_boxes
                ):
                    continue
                lines = []
                span_sizes = []
                for line in block["lines"]:
                    line_text = "".join(span.get("text", "") for span in line.get("spans", []))
                    if line_text.strip():
                        lines.append(line_text.strip())
                        span_sizes.extend(
                            span.get("size", 0)
                            for span in line.get("spans", [])
                            if span.get("text", "").strip()
                        )
                text = "\n".join(lines).strip()
                if not text:
                    continue
                size = max(span_sizes, default=0)
                is_heading = (
                    len(text) <= 120
                    and not text.endswith((".", "!", "?"))
                    and (
                        (typical_size > 0 and size >= typical_size * 1.2)
                        or (text.isupper() and any(char.isalpha() for char in text))
                    )
                )
                level = 1
                if is_heading and heading_sizes:
                    level = min(6, heading_sizes.index(size) + 1) if size in heading_sizes else 1
                elements.append((y0, x0, ContentBlock(text, level if is_heading else None)))

            blocks.extend(item[2] for item in sorted(elements, key=lambda item: (item[0], item[1])))
    return blocks


def _document_metadata(path: Path) -> dict[str, Any]:
    sidecar = path.with_suffix(path.suffix + ".meta.json")
    supplied: dict[str, Any] = {}
    if sidecar.exists():
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DocumentProcessingError(f"Could not read metadata sidecar {sidecar}: {error}") from error
        if not isinstance(loaded, dict):
            raise DocumentProcessingError(f"Metadata sidecar must contain a JSON object: {sidecar}")
        supplied = loaded

    roles = supplied.get("allowed_roles", [])
    if not isinstance(roles, list) or any(not isinstance(role, str) or not role.strip() for role in roles):
        raise DocumentProcessingError(f"'allowed_roles' must be a list of non-empty strings: {sidecar}")
    roles = sorted({role.strip() for role in roles})

    if roles:
        sensitivity = supplied.get("sensitivity", "internal")
        if not isinstance(sensitivity, str) or sensitivity not in SENSITIVITIES:
            raise DocumentProcessingError(
                f"'sensitivity' must be one of {sorted(SENSITIVITIES)}: {sidecar}"
            )
    else:
        sensitivity = "restricted"

    last_updated = supplied.get("last_updated")
    if last_updated is None:
        modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        last_updated = modified.isoformat()
    elif not isinstance(last_updated, str) or not last_updated.strip():
        raise DocumentProcessingError(f"'last_updated' must be a non-empty string: {sidecar}")

    title = supplied.get("title", path.stem)
    department = supplied.get("department", "unknown")
    if not isinstance(title, str) or not title.strip():
        raise DocumentProcessingError(f"'title' must be a non-empty string: {sidecar}")
    if not isinstance(department, str) or not department.strip():
        raise DocumentProcessingError(f"'department' must be a non-empty string: {sidecar}")

    return {
        "title": title.strip(),
        "department": department.strip(),
        "sensitivity": sensitivity,
        "allowed_roles": roles,
        "last_updated": last_updated,
    }


def _chunk_blocks(
    doc_id: str,
    blocks: Iterable[ContentBlock],
    metadata: Mapping[str, Any],
    max_chars: int,
) -> list[tuple[str, dict[str, Any]]]:
    if max_chars < 1:
        raise ValueError("max_chars must be a positive integer.")

    chunks: list[tuple[str, dict[str, Any]]] = []
    heading_path: list[str] = []
    pending: list[str] = []
    pending_length = 0

    def flush() -> None:
        nonlocal pending, pending_length
        if not pending:
            return
        text = "\n\n".join(pending).strip()
        path_text = " > ".join(heading_path)
        chunk_index = len(chunks)
        chunk_id = _stable_id(f"{doc_id}:{chunk_index}:{text}")
        chunk_metadata = {
            "doc_id": doc_id,
            **metadata,
            "heading_path": path_text,
        }
        chunks.append((text, chunk_metadata | {"chunk_id": chunk_id}))
        pending = []
        pending_length = 0

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        if block.heading_level is not None:
            flush()
            level = max(1, min(6, block.heading_level))
            heading_path = heading_path[: level - 1]
            heading_path.append(text)
            continue

        if block.is_table:
            if pending and pending_length + len(text) + 2 > max_chars:
                flush()
            pending.append(text)
            pending_length += len(text) + 2
            if pending_length > max_chars:
                flush()
            continue

        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
        for paragraph in paragraphs:
            if len(paragraph) > max_chars:
                words = paragraph.split()
                fragments: list[str] = []
                current = ""
                for word in words:
                    if current and len(current) + len(word) + 1 > max_chars:
                        fragments.append(current)
                        current = word
                    else:
                        current = f"{current} {word}".strip()
                if current:
                    fragments.append(current)
            else:
                fragments = [paragraph]
            for fragment in fragments:
                if pending and pending_length + len(fragment) + 2 > max_chars:
                    flush()
                pending.append(fragment)
                pending_length += len(fragment) + 2
    flush()
    return chunks


class SentenceTransformerEmbedder:
    """Small adapter keeping the embedding dependency out of document parsing."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "Embedding support requires sentence-transformers; install project requirements."
            ) from error
        self._model = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()


class RAGPipeline:
    """Persistent local Chroma index with role-filtered BM25 + vector retrieval."""

    def __init__(
        self,
        persist_directory: str | Path = ".rag_index",
        *,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedder: Any | None = None,
    ) -> None:
        try:
            import chromadb
        except ImportError as error:
            raise RuntimeError("Vector storage requires chromadb; install project requirements.") from error

        self.embedder = embedder or SentenceTransformerEmbedder(embedding_model)
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._chunks: list[tuple[str, str, dict[str, Any]]] = []
        self._refresh_keyword_index()

    def _refresh_keyword_index(self) -> None:
        stored = self.collection.get(include=["documents", "metadatas"])
        ids = stored.get("ids", [])
        documents = stored.get("documents", [])
        metadatas = stored.get("metadatas", [])
        self._chunks = [
            (chunk_id, text or "", dict(metadata or {}))
            for chunk_id, text, metadata in zip(ids, documents, metadatas)
        ]

    def ingest_folder(self, folder: str | Path, *, max_chars: int = 1800) -> int:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Document folder does not exist or is not a directory: {root}")

        total = 0
        for path in sorted(
            item for item in root.rglob("*")
            if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
        ):
            relative_path = path.relative_to(root).as_posix()
            doc_id = _stable_id(relative_path)
            try:
                metadata = _document_metadata(path)
                suffix = path.suffix.lower()
                if suffix == ".pdf":
                    blocks = _pdf_blocks(path)
                elif suffix == ".docx":
                    blocks = _docx_blocks(path)
                elif suffix in {".md", ".markdown"}:
                    blocks = _markdown_blocks(path.read_text(encoding="utf-8"))
                else:
                    blocks = _plain_text_blocks(path.read_text(encoding="utf-8"))
                chunks = _chunk_blocks(doc_id, blocks, metadata, max_chars)
                ids = [chunk_metadata["chunk_id"] for _, chunk_metadata in chunks]
                documents = [text for text, _ in chunks]
                metadatas = [
                    {key: value for key, value in chunk_metadata.items() if key != "chunk_id"}
                    for _, chunk_metadata in chunks
                ]
                embeddings = [
                    self.embedder.embed(f"{chunk_metadata['title']} {chunk_metadata['heading_path']} {text}")
                    for text, chunk_metadata in chunks
                ]
            except (OSError, UnicodeError, ValueError, RuntimeError) as error:
                raise DocumentProcessingError(f"Could not process document {path}: {error}") from error

            self.collection.delete(where={"doc_id": doc_id})
            if not chunks:
                continue
            self.collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            total += len(chunks)

        self._refresh_keyword_index()
        return total

    def search(
        self,
        query: str,
        user_roles: Sequence[str],
        *,
        k: int = DEFAULT_TOP_K,
        rrf_constant: int = 60,
    ) -> list[SearchResult]:
        return self.search_detailed(query, user_roles, k=k, rrf_constant=rrf_constant)

    def search_detailed(
        self,
        query: str,
        user_roles: Sequence[str],
        *,
        k: int = DEFAULT_TOP_K,
        rrf_constant: int = 60,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty.")
        if k < 1:
            raise ValueError("k must be a positive integer.")
        if rrf_constant < 1:
            raise ValueError("rrf_constant must be a positive integer.")
        roles = {role.strip() for role in user_roles if isinstance(role, str) and role.strip()}
        if not roles:
            return []

        authorized = [
            (chunk_id, text, metadata)
            for chunk_id, text, metadata in self._chunks
            if roles.intersection(metadata.get("allowed_roles", []))
        ]
        if not authorized:
            return []

        from rank_bm25 import BM25Okapi

        corpus = [_tokenize(text) for _, text, _ in authorized]
        query_tokens = _tokenize(query)
        lexical_ranked: list[tuple[str, str, dict[str, Any]]] = []
        keyword_details: dict[str, tuple[float, int]] = {}
        if query_tokens:
            bm25 = BM25Okapi(corpus)
            scores = bm25.get_scores(query_tokens)
            for rank, index in enumerate(
                sorted(range(len(scores)), key=lambda item: scores[item], reverse=True),
                start=1,
            ):
                if scores[index] > 0:
                    chunk_id, _, _ = authorized[index]
                    keyword_details[chunk_id] = (float(scores[index]), rank)
                    lexical_ranked.append(authorized[index])

        role_filter = role_filter_for(sorted(roles))
        semantic = self.collection.query(
            query_embeddings=[self.embedder.embed(query)],
            n_results=min(max(k * 8, 20), len(authorized)),
            where=role_filter,
            include=["documents", "metadatas", "distances"],
        )
        vector_ranked: list[tuple[str, str, dict[str, Any]]] = []
        semantic_details: dict[str, tuple[float, int]] = {}
        semantic_ids = (semantic.get("ids") or [[]])[0]
        semantic_docs = (semantic.get("documents") or [[]])[0]
        semantic_meta = (semantic.get("metadatas") or [[]])[0]
        semantic_distances = (semantic.get("distances") or [[]])[0]
        for rank, (chunk_id, text, metadata, distance) in enumerate(
            zip(semantic_ids, semantic_docs, semantic_meta, semantic_distances),
            start=1,
        ):
            metadata = dict(metadata or {})
            if roles.intersection(metadata.get("allowed_roles", [])):
                vector_ranked.append((chunk_id, text or "", metadata))
                semantic_details[chunk_id] = (1.0 - float(distance), rank)

        scores: dict[str, float] = {}
        records: dict[str, tuple[str, dict[str, Any]]] = {}
        for ranked in (vector_ranked, lexical_ranked):
            for rank, (chunk_id, text, metadata) in enumerate(ranked, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_constant + rank)
                records[chunk_id] = (text, metadata)

        ordered_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:k]
        return [
            SearchResult(
                chunk_id=chunk_id,
                text=records[chunk_id][0],
                metadata=records[chunk_id][1],
                score=scores[chunk_id],
                semantic_score=semantic_details.get(chunk_id, (None, None))[0],
                keyword_score=keyword_details.get(chunk_id, (None, None))[0],
                semantic_rank=semantic_details.get(chunk_id, (None, None))[1],
                keyword_rank=keyword_details.get(chunk_id, (None, None))[1],
            )
            for chunk_id in ordered_ids
        ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest and search local company documents.")
    parser.add_argument("folder", type=Path, help="Folder containing PDF, DOCX, TXT, or Markdown documents.")
    parser.add_argument("--index", type=Path, default=Path(".rag_index"), help="Chroma persistence directory.")
    parser.add_argument("--query", help="Search question; omit to only ingest.")
    parser.add_argument("--role", action="append", default=[], help="Caller role; may be supplied more than once.")
    args = parser.parse_args()

    pipeline = RAGPipeline(args.index)
    ingested = pipeline.ingest_folder(args.folder)
    print(f"Ingested {ingested} chunks.")
    if args.query:
        for result in pipeline.search(args.query, args.role):
            heading = result.metadata.get("heading_path") or "(document start)"
            print(f"\n[{result.metadata['title']} > {heading}] {result.score:.4f}")
            print(result.text)
