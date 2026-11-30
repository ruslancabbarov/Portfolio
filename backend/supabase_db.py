
import os
from supabase import create_client, Client


def get_supabase_client() -> Client:
    """
    Connect to Supabase using backend environment variables.
    """

    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SECRET_KEY")

    if not supabase_url:
        raise RuntimeError("SUPABASE_URL is missing")

    if not supabase_key:
        raise RuntimeError("SUPABASE_SECRET_KEY is missing")

    return create_client(supabase_url, supabase_key)


def test_supabase_connection():
    """
    Test whether the backend can access the documents table.
    """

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
