from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


DEFAULT_COLLECTION_NAME = "obr-user-guide"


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
        model=_get_env("NVIDIA_EMBEDDING_MODEL", "OPENAI_EMBEDDING_MODEL"),
        base_url=_get_env("NVIDIA_LLM_BASE_URL", "NVDIA_LLM_BASE_URL"),
        api_key=_get_env("NVIDIA_LLM_API_KEY", "OPENAI_API_KEY"),
        model_kwargs={"encoding_format": "float"},
        # NVIDIA's OpenAI-compatible endpoint expects raw text inputs rather than
        # token arrays, so we disable LangChain's pre-tokenization path.
        check_embedding_ctx_length=False,
    )

def get_vectorstore() -> Chroma:
    """Returns a persisted Chroma vector store.
    """

    embeddings = build_embeddings()
    root = project_root()
    load_project_env()
    persist_location = os.getenv("VECTOR_STORE_DIR")
    persist_directory = Path(persist_location) if persist_location else root / ".chroma"
    persist_directory.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=os.getenv("VECTOR_COLLECTION_NAME", DEFAULT_COLLECTION_NAME),
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
    )
