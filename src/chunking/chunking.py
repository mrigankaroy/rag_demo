from __future__ import annotations

from time import perf_counter
from statistics import mean
from typing import Any

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_experimental.text_splitter import SemanticChunker

SUPPORTED_CHUNKING_ALGOS = (
    "recursive_character",
    "character",
    "fixed",
    "semantic",
)

CHUNKING_ALGO_ALIASES = {
    "recursive_character": "recursive_character",
    "recursive": "recursive_character",
    "character": "character",
    "char": "character",
    "fixed": "fixed",
    "fixed_size": "fixed",
    "semantic": "semantic",
    "semantic_chunker": "semantic",
}


def normalize_chunking_algorithm(algo_name: str | None) -> str:
    if not algo_name:
        return "recursive_character"

    normalized_name = algo_name.strip().lower()
    canonical_name = CHUNKING_ALGO_ALIASES.get(normalized_name)
    if canonical_name is None:
        raise ValueError(
            "Unsupported chunking algorithm. "
            "Use: 'recursive_character', 'character', 'fixed', or 'semantic'."
        )
    return canonical_name


def _chunk_lengths(documents: list[Any]) -> list[int]:
    return [len(getattr(doc, "page_content", "")) for doc in documents]


def _log_chunking_difference(
    console: Any,
    selected_algo: str,
    chunk_results: dict[str, list[Any]],
    execution_times: dict[str, float],
) -> None:
    baseline_chunks = len(chunk_results[selected_algo])

    console.print("[bold]Chunking algorithm comparison[/bold]")
    for algo_name in SUPPORTED_CHUNKING_ALGOS:
        docs = chunk_results[algo_name]
        lengths = _chunk_lengths(docs)
        chunk_count = len(docs)
        avg_length = round(mean(lengths), 2) if lengths else 0
        min_length = min(lengths) if lengths else 0
        max_length = max(lengths) if lengths else 0
        delta = chunk_count - baseline_chunks
        selected_label = " selected" if algo_name == selected_algo else ""
        execution_time = execution_times.get(algo_name, 0.0)

        console.print(
            f" - {algo_name}: chunks={chunk_count} "
            f"(delta_vs_selected={delta:+d}) avg_chars={avg_length} "
            f"min={min_length} max={max_length} "
            f"time={execution_time:.4f}s{selected_label}"
        )


def chunking_based_on_algorithm(
    documents: list[Any],
    console: Any,
    algo_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embeddings: Any | None = None,
) -> list[Any]:
    """Split documents with every supported algorithm, log differences, and return the selected result."""
    selected_algo = normalize_chunking_algorithm(algo_name)
    chunk_results: dict[str, list[Any]] = {}
    execution_times: dict[str, float] = {}

    for supported_algo in SUPPORTED_CHUNKING_ALGOS:
        splitter = chunking_based_on_algo(
            algo_name=supported_algo,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embeddings=embeddings,
        )
        start_time = perf_counter()
        chunk_results[supported_algo] = splitter.split_documents(documents)
        execution_times[supported_algo] = perf_counter() - start_time

    _log_chunking_difference(console, selected_algo, chunk_results, execution_times)
    return chunk_results[selected_algo]


def chunking_based_on_algo(
    algo_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embeddings: Any | None = None,
) -> Any:
    """Return a LangChain text splitter for the requested algorithm."""
    normalized_name = normalize_chunking_algorithm(algo_name)

    if normalized_name == "recursive_character":
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    if normalized_name == "character":
        return CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\n",
        )

    if normalized_name == "fixed":
        # Use an uncommon separator so we effectively ignore natural boundaries
        # and produce more uniform chunk sizes.
        return CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator="\u0000",
        )

    if normalized_name == "semantic":
        if embeddings is None:
            from src.vector_store import build_embeddings

            embeddings = build_embeddings()

        # You can choose different breakpoint types: "percentile", "standard_deviation", or "interquartile"
        return SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=70,  # Lower = more chunks; Higher = fewer, larger chunks
        )
