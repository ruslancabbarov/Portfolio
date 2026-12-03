
import os

from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()


def get_supabase_client() -> Client:
    """Connect to Supabase using backend environment variables."""

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SECRET_KEY")

    if not supabase_url:
        raise RuntimeError("SUPABASE_URL is missing")

    if not supabase_key:
        raise RuntimeError("SUPABASE_SECRET_KEY is missing")

    return create_client(supabase_url, supabase_key)


def test_supabase_connection():
    """Test access to the documents table."""

    client = get_supabase_client()

    result = (
        client.table("documents")
        .select("id", count="exact")
        .limit(1)
        .execute()
    )

    return {
        "connected": True,
        "table": "documents",
        "rows": result.count
    }


def insert_document(
    source_id: str,
    chunk_index: int,
    content: str,
    embedding: list[float],
    metadata: dict
):
    """Insert one embedded document chunk."""

    client = get_supabase_client()

    result = client.table("documents").upsert(
        {
            "source_id": source_id,
            "chunk_index": chunk_index,
            "content": content,
            "embedding": embedding,
            "metadata": metadata
        },
        on_conflict="source_id,chunk_index"
    ).execute()

    return result.data


def search_documents(
    query_embedding: list[float],
    match_count: int = 5,
    filter: dict | None = None
):
    """Retrieve the most relevant document chunks."""

    client = get_supabase_client()

    result = client.rpc(
        "match_document",
        {
            "query_embedding": query_embedding,
            "match_count": match_count,
            "filter": filter or {}
        }
    ).execute()

    return result.data


def list_documents(
    page_size: int = 500,
    max_rows: int = 10000
):
    """Fetch document metadata using safe pagination."""

    if page_size < 1 or max_rows < 1:
        raise ValueError("Pagination limits must be positive.")

    client = get_supabase_client()
    documents = []

    for offset in range(0, max_rows, page_size):
        end = min(offset + page_size, max_rows) - 1

        result = (
            client.table("documents")
            .select("source_id, chunk_index, metadata")
            .order("id")
            .range(offset, end)
            .execute()
        )

        batch = result.data or []
        documents.extend(batch)

        if len(batch) < (end - offset + 1):
            break

    return documents
