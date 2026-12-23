"""Supabase document storage and vector-search operations."""

import os
import re
import sys

from dotenv import load_dotenv
from supabase import create_client, Client
from supabase.lib.client_options import SyncClientOptions


if sys.platform != "emscripten":
    load_dotenv()


_worker_client: Client | None = None
_worker_bindings: tuple[str, str] | None = None


def configure_worker_bindings(supabase_url: str, supabase_key: str) -> None:
    global _worker_client, _worker_bindings

    bindings = (supabase_url, supabase_key)
    if _worker_bindings == bindings and _worker_client is not None:
        return

    # httpx2 selects the JavaScript Fetch transport under Pyodide.
    import httpx2

    options = SyncClientOptions(
        httpx_client=httpx2.Client(timeout=30.0)
    )
    _worker_client = create_client(
        supabase_url,
        supabase_key,
        options=options,
    )
    _worker_bindings = bindings


def get_supabase_client() -> Client:
    """Connect to Supabase using backend environment variables."""

    if _worker_client is not None:
        return _worker_client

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


def _repository_from_source_id(source_id: str) -> str | None:
    if not source_id.startswith("github:"):
        return None

    repository = source_id[len("github:"):].split(":", 1)[0]
    if re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", repository):
        return repository
    return None


def _escape_like_literal(value: str) -> str:
    return (
        value
        .replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )


def find_repository_by_name(repository: str) -> str | None:
    """Resolve an exact repository path from metadata or known GitHub IDs."""

    repository = repository.strip()
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+", repository):
        return None

    client = get_supabase_client()
    result = (
        client.table("documents")
        .select("metadata")
        .eq("metadata->>repository", repository)
        .limit(1)
        .execute()
    )

    for row in result.data or []:
        candidate = (row.get("metadata") or {}).get("repository")
        if candidate and candidate.casefold() == repository.casefold():
            return candidate

    legacy_source_id = f"github:{repository}"
    result = (
        client.table("documents")
        .select("source_id")
        .eq("source_id", legacy_source_id)
        .limit(1)
        .execute()
    )

    for row in result.data or []:
        candidate = _repository_from_source_id(row.get("source_id") or "")
        if candidate and candidate.casefold() == repository.casefold():
            return candidate

    # Current file-level source IDs have the confirmed form
    # github:{owner}/{repo}:{path}; only the path suffix is variable.
    source_id_prefix = _escape_like_literal(f"github:{repository}:")
    result = (
        client.table("documents")
        .select("source_id")
        .like("source_id", f"{source_id_prefix}%")
        .limit(1)
        .execute()
    )

    for row in result.data or []:
        candidate = _repository_from_source_id(row.get("source_id") or "")
        if candidate and candidate.casefold() == repository.casefold():
            return candidate

    return None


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
