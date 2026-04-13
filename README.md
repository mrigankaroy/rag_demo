# RAG Demo

A small RAG demo that:

- loads PDF documents from `doc/`
- splits them into chunks with configurable chunking strategies
- stores embeddings in a persisted Chroma vector database
- retrieves context with vector and lexical search helpers
- asks an LLM grounded by the retrieved passages

Configuration is loaded from `.env` or `src/.env`.

## Run

```bash
uv run main.py
```

## Project Flow

The main flow in `main.py`     

## Environment Variables

### Required

- `NVIDIA_EMBEDDING_MODEL`
- `NVIDIA_LLM_BASE_URL`
- `NVIDIA_LLM_API_KEY`
- `NVIDIA_LLM_MODEL`
- `CHUNKING_ALGORITHM`

### Optional

- `VECTOR_STORE_DIR`
- `VECTOR_COLLECTION_NAME`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`

## Chunking Logic

Chunking is implemented in `src/chunking/chunking.py` through:

```python
chunking_based_on_algo(
    algo_name: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embeddings=None,
)
```

The function normalizes the algorithm name with `strip().lower()` and returns a LangChain splitter instance based on the selected strategy.

### Recursive character chunking

Agent recursively splits by document structure: headers -> sections -> paragraphs -> sentences.

- Pros: Structure aware honours markdown headers, HTML tags, JSON keys. 
- Cons: Requires document structure parsing; different lo gic per file type. 
- Tools: LangChain RecursiveCharacterTextSplitter, Unstructured.io.

Aliases:

- `recursive_character`
- `recursive`

Implementation:

- Uses `RecursiveCharacterTextSplitter`
- Default `chunk_size=1000`
- Default `chunk_overlap=200`
- Separators are `["\n\n", "\n", " ", ""]`

Behavior:

- Tries larger text boundaries first
- Falls back to smaller boundaries when needed
- Best fit when you want chunking that respects document structure more naturally

### Character chunking

The agent splits text into a predefined, static number of characters regardless of content, usually with an "overlap" to maintain context between chunks.

- Pros: Extremely low computational overhead. No complex parsing required.
- Cons: Often splits words, sentences, or paragraphs in the middle, losing semantic meaning. 
- Tools: LangChain CharacterTextSplitter.

Aliases:

- `character`
- `char`

Implementation:

- Uses `CharacterTextSplitter`
- Default `chunk_size=1000`
- Default `chunk_overlap=200`
- Separator is `"\n"`

Behavior:

- Splits mainly around newline boundaries
- Useful for simpler text where line breaks are meaningful

### Fixed-size chunking

The agent splits text into a predefined, static number of characters (or tokens) regardless of the document's layout.

- Pros: Easiest to implement; computationally "cheap"; guarantees chunks fit perfectly within a model's context window.
- Cons: Context blind; frequently cuts in the middle of words, sentences, or important data points, leading to fragmented information.
- Tools: LangChain CharacterTextSplitter, Python textwrap module, basic string slicing.

Aliases:

- `fixed`
- `fixed_size`

Implementation:

- Uses `CharacterTextSplitter`
- Default `chunk_size=1000`
- Default `chunk_overlap=200`
- Separator is `"\u0000"`

Behavior:

- Uses an uncommon separator intentionally
- Effectively ignores natural text boundaries
- Produces more uniform chunk sizes

### Semantic chunking

Agent splits text based on meaningful shifts in topic or "semantic similarity" rather than character counts or syntax.

- Pros: High context retention; ensures related information stays together, significantly improving RAG retrieval accuracy.
- Cons: High computational cost (requires an embedding model for every split); slower than character-based methods.
- Tools: LangChain SemanticChunker, LlamaIndex SemanticSplitterNodeParser, Python Sentence-Transformers.

Aliases:

- `semantic`
- `semantic_chunker`

Implementation:

- Uses `SemanticChunker`
- If `embeddings` is not passed, it imports and calls `build_embeddings()`
- `breakpoint_threshold_type="percentile"`
- `breakpoint_threshold_amount=70`

Behavior:

- Splits content using semantic similarity rather than only character counts
- Lower breakpoint values produce more chunks
- Higher breakpoint values produce fewer, larger chunks

### Invalid algorithm handling

If an unsupported algorithm is passed, the function raises:

```python
ValueError(
    "Unsupported chunking algorithm. "
    "Use: 'recursive_character', 'character', 'fixed', or 'semantic'."
)
```

### Comparison between differnt chunking strategies

```bash
Chunking algorithm comparison
 - recursive_character: chunks=752 (delta_vs_selected=+420) avg_chars=791.09 min=98 max=1000 time=0.0128s
 - character: chunks=754 (delta_vs_selected=+422) avg_chars=790.12 min=98 max=1000 time=0.0095s
 - fixed: chunks=332 (delta_vs_selected=+0) avg_chars=1654.42 min=98 max=5625 time=0.0027s selected
 - semantic: chunks=1768 (delta_vs_selected=+1436) avg_chars=309.29 min=1 max=3105 time=203.7671s
```

## Vector Search Logic

Vector search helpers live in `src/vectorsearch/vector_serach.py`.

### 1. Similarity search preview

Function:

```python
similarity_search_preview(console, query, k=5)
```

Behavior:

- Calls `get_vectorstore()`
- Runs `vs.similarity_search(query, k=k)`
- Prints a console-friendly preview of the top matches
- Reads `source` from document metadata
- Replaces newlines in the preview with spaces
- Truncates previews longer than 220 characters

This is mainly a display helper for quick inspection of retrieval output.

### 2. Similarity search

Function:

```python
similarity_search(query, k=5)
```

Behavior:

- Calls `get_vectorstore()`
- Runs `vectorstore.similarity_search(query, k=k)`
- Returns a formatted string instead of printing to the console
- Includes one section per hit in the form:

```text
[1] source=<source>
<page content>
```

- Returns `"No relevant documents found."` when there are no matches

This helper is what `search_knowledge_tool(...)` uses in `main.py` for agent grounding.

### 3. Lexical search

Function:

```python
lexical_search(console, query, k=5)
```

Behavior:

- Performs BM25 search over stored chunk text
- Pulls raw documents and metadata directly from the Chroma collection with:

```python
vs._collection.get(include=["documents", "metadatas"])
```

- Tokenizes text with `_tokenize_for_lexical(...)`
- Builds a `BM25Okapi` index over the stored chunks
- Scores the query tokens against every stored chunk
- Sorts scores descending and prints the top `k` hits

Tokenization details:

- lowercases text
- extracts only alphanumeric tokens using `re.findall(r"[a-z0-9]+", ...)`

Output formatting:

- uses `_fmt_hit(...)`
- shows `source`
- shows BM25 score
- truncates previews longer than 220 characters

If no documents exist in the collection, it prints `No documents in the collection.`

### 4. Semantic search

Function:

```python
semantic_search(console, query, k=5)
```

Behavior:

- Performs vector similarity search through Chroma
- Calls `vs.similarity_search_with_score(query, k=k)`
- Prints ranked hits with metadata and score

Score note:

- the code explicitly notes that score meaning depends on the distance metric
- lower scores can be better depending on how the backend reports similarity

If no matches are returned, it prints `No hits.`

### 5. Hybrid search

There is currently no standalone `hybrid_search(...)` function implemented in `src/vectorsearch/vector_serach.py`.

What the code already provides for a future hybrid strategy:

- lexical retrieval with BM25 through `lexical_search(...)`
- semantic retrieval with Chroma vectors through `semantic_search(...)`
- reusable preview/formatting helpers for displaying ranked hits

So, at the moment:

- lexical search is implemented
- semantic search is implemented
- hybrid search is not yet implemented as a dedicated function

## Vector DB Logic

Vector database logic lives in `src/vector_store/vectorestore.py`.

### Project root and env loading

Helper functions:

- `project_root()` returns `Path(__file__).resolve().parents[2]`
- `load_project_env()` looks for environment files in:
  - `<project-root>/.env`
  - `<project-root>/src/.env`

It loads the first existing file(s) with `load_dotenv(..., override=False)`.

### Environment resolution helper

`_get_env(*names)`:

- checks environment variable names in order
- returns the first non-empty value found
- returns `None` if none are set

### Embedding class

`NVIDIARetrieverEmbeddings` extends `OpenAIEmbeddings`.

It customizes embedding calls for NVIDIA's OpenAI-compatible endpoint:

- `embed_documents(...)` sends `extra_body={"input_type": "passage"}`
- `embed_query(...)` sends `extra_body={"input_type": "query"}`

This ensures document chunks and user queries are embedded in the correct mode.

### Building embeddings

`build_embeddings()`:

- calls `load_project_env()`
- creates `NVIDIARetrieverEmbeddings(...)`
- reads:
  - `NVIDIA_EMBEDDING_MODEL`
  - `NVIDIA_LLM_BASE_URL`
  - `NVIDIA_LLM_API_KEY`
- sets `model_kwargs={"encoding_format": "float"}`
- sets `check_embedding_ctx_length=False`

Why `check_embedding_ctx_length=False` is disabled:

- the NVIDIA OpenAI-compatible endpoint expects raw text inputs
- this avoids LangChain's pre-tokenization path

### Creating the vector store

`get_vectorstore()` returns a persisted `Chroma` instance.

Behavior:

- builds embeddings with `build_embeddings()`
- resolves the project root
- loads env values again with `load_project_env()`
- reads `VECTOR_STORE_DIR`
- if `VECTOR_STORE_DIR` is not set, defaults to `<project-root>/.chroma`
- creates the persistence directory with `mkdir(parents=True, exist_ok=True)`
- returns `Chroma(...)` configured with:
  - `collection_name=os.getenv("VECTOR_COLLECTION_NAME", DEFAULT_COLLECTION_NAME)`
  - `persist_directory=str(persist_directory)`
  - `embedding_function=embeddings`

Defaults:

- default collection name: `obr-user-guide`
- default persist directory: `.chroma` in the project root

## Notes

- The vector store is recreated in the demo flow after deleting the existing collection so the run stays deterministic.
- Document metadata is enriched with the PDF file name as `source`, which is later shown in retrieval output.
- The current README reflects the code as it exists today, including the fact that hybrid search is not yet implemented as a separate helper.
