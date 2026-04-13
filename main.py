import os
from rich.console import Console
from dotenv import load_dotenv
from src.vector_store import (
    get_vectorstore,
    build_embeddings,
    load_project_env,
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

    # Re-create handle after delete (keeps demo deterministic)
    _ = get_vectorstore()

def main():
    console = Console()
    try:
        create_reset_store(console)
    except Exception as exc:
        console.print(f"[red]{exc}[/red]")



if __name__ == "__main__":
    main()
