from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


DEFAULT_COLLECTION_NAME = "obr-user-guide"
_VECTORSTORE_CACHE: dict[tuple[str, str], Chroma] = {}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_project_env() -> None:
    root = project_root()
    for candidate in (root / ".env", root / "src" / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def _get_env(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


class NVIDIARetrieverEmbeddings(OpenAIEmbeddings):
    """OpenAI-compatible NVIDIA embeddings with query/passage mode handling."""

    def embed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: object
    ) -> list[list[float]]:
        return super().embed_documents(
            texts,
            chunk_size=chunk_size,
            extra_body={"input_type": "passage"},
            **kwargs,
        )

    def embed_query(self, text: str, **kwargs: object) -> list[float]:
        return super().embed_documents(
            [text],
            extra_body={"input_type": "query"},
            **kwargs,
        )[0]


def build_embeddings() -> OpenAIEmbeddings:
    load_project_env()
    return NVIDIARetrieverEmbeddings(
        model=_get_env("NVIDIA_EMBEDDING_MODEL"),
        base_url=_get_env("NVIDIA_LLM_BASE_URL"),
        api_key=_get_env("NVIDIA_LLM_API_KEY"),
        model_kwargs={"encoding_format": "float"},
        # NVIDIA's OpenAI-compatible endpoint expects raw text inputs rather than
        # token arrays, so we disable LangChain's pre-tokenization path.
        check_embedding_ctx_length=False,
    )


def _vectorstore_config() -> tuple[str, str]:
    root = project_root()
    load_project_env()
    persist_location = os.getenv("VECTOR_STORE_DIR")
    persist_directory = Path(persist_location) if persist_location else root / ".chroma"
    persist_directory.mkdir(parents=True, exist_ok=True)
    collection_name = os.getenv("VECTOR_COLLECTION_NAME", DEFAULT_COLLECTION_NAME)
    return str(persist_directory), collection_name


def clear_vectorstore_cache() -> None:
    """Clears the cached in-process Chroma handles."""

    _VECTORSTORE_CACHE.clear()


def get_vectorstore(*, force_reload: bool = False) -> Chroma:
    """Returns a persisted Chroma vector store.

    Reuses an existing in-process Chroma handle by default so callers work with
    the same collection client instead of constructing a new one every time.
    """

    persist_directory, collection_name = _vectorstore_config()
    cache_key = (persist_directory, collection_name)

    if force_reload:
        _VECTORSTORE_CACHE.pop(cache_key, None)

    cached = _VECTORSTORE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    embeddings = build_embeddings()
    vectorstore = Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    _VECTORSTORE_CACHE[cache_key] = vectorstore

    return vectorstore
