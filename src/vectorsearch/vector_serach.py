"""Vector search helpers module."""
import re
from typing import Any

from rich.console import Console
from src.vector_store import (
    get_vectorstore,
)
from rank_bm25 import BM25Okapi

def similarity_search_preview(console: Console, query: str, k: int = 5) -> None:
    console.print("[bold] Similarity search preview (retrieval result)[/bold]")
    console.print(f"Query: [bold cyan]{query}[/bold cyan]")

    vs = get_vectorstore()
    hits = vs.similarity_search(query, k=k)
    if not hits:
        console.print("No hits.")
        return

    for i, d in enumerate(hits, start=1):
        src = d.metadata.get("source", "unknown")
        preview = d.page_content.strip().replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:220] + "…"
        console.print(f"[bold]{i}.[/bold] source={src} | {preview}")


def similarity_search(query: str ,k: int = 5) -> str:
    """Search Vector Store ."""

    vectorstore = get_vectorstore()
    docs = vectorstore.similarity_search(query, k=k)
    if not docs:
        return "No relevant documents found."

    parts: list[str] = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        parts.append(f"[{i}] source={src}\n{d.page_content}")
    return "\n\n".join(parts)


def _tokenize_for_lexical(text: str) -> list[str]:
    # Very small tokenizer: lowercase + alnum word tokens.
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _fmt_hit(doc_text: str, meta: dict[str, Any] | None, score: float | None = None) -> str:
    meta = meta or {}
    src = meta.get("source", "unknown")
    preview = (doc_text or "").strip().replace("\n", " ")
    if len(preview) > 220:
        preview = preview[:220] + "…"
    score_part = f" score={score:.4f} |" if score is not None else " |"
    return f"source={src}{score_part} {preview}"


def _doc_key(doc_text: str, meta: dict[str, Any] | None) -> tuple[str, str, str]:
    meta = meta or {}
    return (
        str(meta.get("source", "unknown")),
        str(meta.get("page", "")),
        doc_text,
    )


def _get_stored_chunks() -> tuple[list[str], list[dict[str, Any]]]:
    vs = get_vectorstore()
    raw = vs._collection.get(include=["documents", "metadatas"])  # noqa: SLF001
    texts: list[str] = raw.get("documents", []) or []
    metas: list[dict[str, Any]] = raw.get("metadatas", []) or []
    return texts, metas


def _lexical_ranked_hits(query: str, k: int) -> list[tuple[str, dict[str, Any], float]]:
    texts, metas = _get_stored_chunks()
    if not texts:
        return []

    tokenized_corpus = [_tokenize_for_lexical(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    q_tokens = _tokenize_for_lexical(query)
    scores = bm25.get_scores(q_tokens)
    top = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:k]

    return [
        (texts[i], metas[i] if i < len(metas) else {}, float(scores[i]))
        for i in top
    ]


def _semantic_ranked_hits(query: str, k: int) -> list[tuple[str, dict[str, Any], float]]:
    vs = get_vectorstore()
    hits = vs.similarity_search_with_score(query, k=k)
    return [
        (doc.page_content, doc.metadata or {}, float(score))
        for doc, score in hits
    ]


def lexical_search(console: Console, query: str, k: int = 5) -> None:
    """Lexical search (BM25) over the stored chunk texts."""

    console.print("[bold] Lexical search (BM25 over stored chunks)[/bold]")
    console.print(f"Query: [bold cyan]{query}[/bold cyan]")

    hits = _lexical_ranked_hits(query, k)
    if not hits:
        console.print("No documents in the collection.")
        return

    for rank, (doc_text, meta, score) in enumerate(hits, start=1):
        console.print(f"[bold]{rank}.[/bold] {_fmt_hit(doc_text, meta, score)}")



def semantic_search(console: Console, query: str, k: int = 5) -> None:
    """Semantic search using Chroma vector similarity."""

    console.print("[bold] Semantic search (vector similarity)[/bold]")
    console.print(f"Query: [bold cyan]{query}[/bold cyan]")

    hits = _semantic_ranked_hits(query, k)
    if not hits:
        console.print("No hits.")
        return

    for i, (doc_text, meta, score) in enumerate(hits, start=1):
        # Note: score meaning depends on distance metric (lower can be better).
        console.print(f"[bold]{i}.[/bold] {_fmt_hit(doc_text, meta, score)}")


def hybrid_search(console: Console, query: str, k: int = 5) -> None:
    """Hybrid search via reciprocal rank fusion over lexical and semantic hits."""

    console.print("[bold] Hybrid search (BM25 + vector RRF)[/bold]")
    console.print(f"Query: [bold cyan]{query}[/bold cyan]")

    lexical_hits = _lexical_ranked_hits(query, k)
    semantic_hits = _semantic_ranked_hits(query, k)
    if not lexical_hits and not semantic_hits:
        console.print("No hits.")
        return

    fused: dict[tuple[str, str, str], dict[str, Any]] = {}
    rrf_k = 60

    for rank, (doc_text, meta, lexical_score) in enumerate(lexical_hits, start=1):
        key = _doc_key(doc_text, meta)
        entry = fused.setdefault(
            key,
            {
                "doc_text": doc_text,
                "meta": meta,
                "rrf_score": 0.0,
                "lexical_score": None,
                "semantic_score": None,
            },
        )
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["lexical_score"] = lexical_score

    for rank, (doc_text, meta, semantic_score) in enumerate(semantic_hits, start=1):
        key = _doc_key(doc_text, meta)
        entry = fused.setdefault(
            key,
            {
                "doc_text": doc_text,
                "meta": meta,
                "rrf_score": 0.0,
                "lexical_score": None,
                "semantic_score": None,
            },
        )
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["semantic_score"] = semantic_score

    ranked = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )[:k]

    for rank, item in enumerate(ranked, start=1):
        console.print(
            f"[bold]{rank}.[/bold] {_fmt_hit(item['doc_text'], item['meta'])} "
            f"(rrf={item['rrf_score']:.4f}, "
            f"bm25={item['lexical_score'] if item['lexical_score'] is not None else 'n/a'}, "
            f"vector={item['semantic_score'] if item['semantic_score'] is not None else 'n/a'})"
        )

