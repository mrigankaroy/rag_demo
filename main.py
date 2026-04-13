import os
import asyncio
import traceback
from pathlib import Path
from typing import Any
from rich.console import Console
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from src.vector_store import (
    get_vectorstore,
    build_embeddings,
    load_project_env,
)
from src.chunking import (
    chunking_based_on_algorithm,
    chunking_based_on_algo,
    )
from src.vectorsearch import (
    semantic_search,
    similarity_search,
    lexical_search,
    hybrid_search,
    )

load_dotenv()
load_project_env()

def create_reset_store(console: Console) -> None:
    console.print("[bold]Step 1: Build embeddings + create/reset the vector store[/bold]")

    embeddings = build_embeddings()
    console.print(
        f"Embeddings model: [cyan]{os.getenv('NVIDIA_EMBEDDING_MODEL')}[/cyan] "
        f"(via OpenAI-compatible endpoint at {os.getenv('NVIDIA_LLM_BASE_URL') or os.getenv('NVDIA_LLM_BASE_URL')})"
    )

    query_vector = embeddings.embed_query("How do embeddings work?")
    print(f"Query Vector Length: {len(query_vector)}")
    print(f"First 3 values: {query_vector[:3]}")

    vectorstore = get_vectorstore()
    try:
        vectorstore.delete_collection()
        console.print("Deleted existing collection for a clean demo.")
    except Exception:
        console.print("No existing collection to delete (first run is fine).")

    # Re-create the handle after delete so the next step starts cleanly.
    _ = get_vectorstore(force_reload=True)


def add_documents(console: Console) -> None:
    console.print("[bold] Add documents to the store[/bold]")

    vectorstore = get_vectorstore()

    doc_dir = Path(__file__).resolve().parents[0] / "doc"
    console.print(f"Doc dir: [green]{doc_dir}[/green]")
    pdf_paths = sorted(doc_dir.glob("*.pdf"))
    if not pdf_paths:
        console.print(f"No PDF files found in: [yellow]{doc_dir}[/yellow]")
        return

    docs = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        loaded = loader.load()
        # Ensure a stable, informative source value (file name) for later display.
        for d in loaded:
            d.metadata = {**(d.metadata or {}), "source": pdf_path.name}
        docs.extend(loaded)

    chnk_algo = os.getenv("CHUNKING_ALGORITHM")
    chnk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chnk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))

    splitter = chunking_based_on_algo(
        algo_name=chnk_algo,
        chunk_size=chnk_size,
        chunk_overlap=chnk_overlap,
    )

    docs = splitter.split_documents(docs)

    console.print(
        f"Loaded {len(pdf_paths)} PDF files into {len(docs)} chunks. Adding to vector store…\n"
        f"Chunking: algo={chnk_algo} size={chnk_size} "
        f"overlap={chnk_overlap}"
    )
    vectorstore.add_documents(docs)
    console.print(f"Persisted DB at: [cyan]{os.getenv('VECTOR_STORE_DIR')}[/cyan]")

def compare_different_chunking_algorithm(console: Console) -> None:
    console.print("[bold] Compare between different types of chunking algorithms [/bold]")
    
    doc_dir = Path(__file__).resolve().parents[0] / "doc"
    console.print(f"Doc dir: [green]{doc_dir}[/green]")
    pdf_paths = sorted(doc_dir.glob("*.pdf"))
    if not pdf_paths:
        console.print(f"No PDF files found in: [yellow]{doc_dir}[/yellow]")
        return

    docs = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        loaded = loader.load()
        # Ensure a stable, informative source value (file name) for later display.
        for d in loaded:
            d.metadata = {**(d.metadata or {}), "source": pdf_path.name}
        docs.extend(loaded)
    
    embeddings = build_embeddings()
    chnk_algo = os.getenv("CHUNKING_ALGORITHM") or "recursive_character"
    chnk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chnk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
    chunked_docs = chunking_based_on_algorithm(
        documents=docs,
        console=console,
        algo_name=chnk_algo,
        chunk_size=chnk_size,
        chunk_overlap=chnk_overlap,
        embeddings=embeddings,
    )

    console.print(
        f"Selected chunking algorithm [cyan]{chnk_algo}[/cyan] created "
        f"[green]{len(chunked_docs)}[/green] chunks."
    )

def compare_different_search(console: Console, query: str) -> None:
    console.print("[bold] Compare between different types of serach algorithms [/bold]")

    console.print("[bold green] Semantic search [/bold green]")
    semantic_search(console, query)

    console.print("[bold green] Lexical search [/bold green]")
    lexical_search(console, query)

    console.print("[bold green] Hybrid search [/bold green]")
    hybrid_search(console, query)


@tool
def search_knowledge_tool(query: str) -> str:
    """Search the indexed Oracle Business Rule knowledge base for relevant passages."""
    return similarity_search(query)

async def ask_with_agent(console: Console, question: str) -> None:

    # Use a model that is explicitly good at tool/function calling. 
    llm = ChatOpenAI(
        model=os.getenv('NVIDIA_LLM_MODEL'),
        base_url=os.getenv('NVIDIA_LLM_BASE_URL'),
        api_key=os.getenv('NVIDIA_LLM_API_KEY')
    )

    console.print(
        f"LLM model: [cyan]{os.getenv('NVIDIA_LLM_MODEL')}[/cyan] "
    )

    system_prompt = (
        "You are a helpful assistant for Oracle Business Rule. "
        "When the user asks about oracle business rule, use the tool "
        "search_knowledge_tool to look it up. "
        "Only answer using relevant information from the tool output. "
        "If the tool does not contain the answer, say you don't know."  
    )

    agent = create_agent(
        model=llm,
        tools=[search_knowledge_tool],
        system_prompt=system_prompt,
        debug=False,
    )

    console.print("[bold]Ask the question (now grounded by retrieval)[/bold]")
    console.print(f"[bold cyan]User:[/bold cyan] {question}")

    result: dict[str, Any] = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
    #console.print(f"[bold green]Assistant:[/bold green] {result}\n")
    messages = result.get("messages", [])
    answer = str(messages[-1].content) if messages else "(no response)"
    console.print(f"[bold green]Assistant:[/bold green] {answer}\n")


def main():
    console = Console()
    try:
        create_reset_store(console)
        add_documents(console)
        question = "How do oracle rule engine works?"

        #semantic_search(console, question)
        #compare_different_chunking_algorithm(console)

        #compare_different_search(console, question)
        
        #console.print(f"[bold green]similarity_search result:[/bold green] {similarity_search(question)}\n")
        asyncio.run(ask_with_agent(console, question))
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")
        console.print(traceback.format_exc())



if __name__ == "__main__":
    main()
