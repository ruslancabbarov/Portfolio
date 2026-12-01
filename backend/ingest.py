
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from supabase_db import get_supabase_client


# ==========================================
# ENVIRONMENT
# ==========================================

load_dotenv()


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROFILE_PATH = BASE_DIR / "data" / "profile.json"

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

SOURCE_ID = "profile"

MAX_RETRIES = 3
RETRY_DELAY = 2


# ==========================================
# OPENAI CLIENT
# ==========================================

def get_embedding_client():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing from environment variables."
        )

    return OpenAI(
        api_key=api_key,
        timeout=60,
        max_retries=0
    )


# ==========================================
# TEXT CLEANING
# ==========================================

def remove_sensitive_data(text: str) -> str:
    """
    Remove phone numbers before sending text
    to the embedding API.
    """

    phone_pattern = r"\+?\d[\d\s().-]{7,}\d"

    return re.sub(
        phone_pattern,
        "[phone number removed]",
        text
    )


def contains_excluded_content(chunk: dict) -> bool:
    """
    Exclude AIESEC-related sections
    from the knowledge base.
    """

    combined_text = " ".join([
        str(chunk.get("title", "")),
        str(chunk.get("keywords", "")),
        str(chunk.get("text", ""))
    ])

    return bool(
        re.search(
            r"aiesec",
            combined_text,
            re.IGNORECASE
        )
    )


# ==========================================
# OPENAI EMBEDDINGS
# ==========================================

def create_embedding(
    client: OpenAI,
    text: str
) -> list[float]:

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
        dimensions=EMBEDDING_DIMENSIONS
    )

    embedding = response.data[0].embedding

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
            f"received {len(embedding)}"
        )

    return embedding


def create_embedding_safely(
    client: OpenAI,
    text: str
):
    """
    Creates an embedding with retry handling.

    Returns:
        embedding: list[float] or None
    """

    for attempt in range(MAX_RETRIES):

        try:

            return create_embedding(
                client,
                text
            )

        except Exception as error:

            if attempt < MAX_RETRIES - 1:

                delay = RETRY_DELAY * (attempt + 1)

                print(
                    f"OpenAI embedding error "
                    f"({attempt + 1}/{MAX_RETRIES}): {error}"
                )

                print(f"Retrying in {delay} seconds...")
                time.sleep(delay)

            else:

                print(
                    f"Embedding failed after "
                    f"{MAX_RETRIES} attempts: {error}"
                )

                return None

    return None


# ==========================================
# PROFILE PREPARATION
# ==========================================

def prepare_profile_chunks(profile_data: dict):

    chunks = profile_data.get("chunks", [])

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(
            "profile.json must contain a non-empty 'chunks' list"
        )

    prepared_chunks = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            print("Skipping invalid profile section.")
            continue

        if contains_excluded_content(chunk):

            print(
                f"Skipping excluded section: "
                f"{chunk.get('title', 'Untitled')}"
            )

            continue

        title = remove_sensitive_data(
            str(chunk.get("title", ""))
        )

        keywords = chunk.get("keywords", [])
        body = remove_sensitive_data(
            str(chunk.get("text", ""))
        )

        if isinstance(keywords, list):

            keywords_text = ", ".join(
                remove_sensitive_data(str(item))
                for item in keywords
            )

        else:

            keywords_text = remove_sensitive_data(
                str(keywords)
            )

        if not body.strip():

            print(
                f"Skipping empty section: {title}"
            )

            continue

        content = (
            f"Title: {title}\n"
            f"Keywords: {keywords_text}\n"
            f"Content: {body}"
        ).strip()

        prepared_chunks.append({
            "title": title,
            "keywords": keywords_text,
            "content": content
        })

    if not prepared_chunks:
        raise ValueError(
            "No valid profile sections found to ingest"
        )

    return prepared_chunks


# ==========================================
# SUPABASE INGESTION
# ==========================================

def main():

    print("=" * 55)
    print("PROFILE RAG INGESTION")
    print("Embedding provider: OpenAI")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dimensions: {EMBEDDING_DIMENSIONS}")
    print("=" * 55)

    if not PROFILE_PATH.exists():
        raise FileNotFoundError(
            f"Profile file not found: {PROFILE_PATH}"
        )

    with open(
        PROFILE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        profile_data = json.load(file)

    prepared_chunks = prepare_profile_chunks(
        profile_data
    )

    embedding_client = get_embedding_client()
    supabase = get_supabase_client()

    print(
        f"\nStarting ingestion of "
        f"{len(prepared_chunks)} profile sections...\n"
    )

    successful_chunks = 0
    failed_chunks = 0

    for index, chunk in enumerate(prepared_chunks):

        print(
            f"[{index + 1}/{len(prepared_chunks)}] "
            f"{chunk['title']}"
        )

        embedding = create_embedding_safely(
            embedding_client,
            chunk["content"]
        )

        if embedding is None:

            failed_chunks += 1

            print(
                f"Skipping section due to embedding failure: "
                f"{chunk['title']}"
            )

            continue

        try:

            metadata = {
                "source": "profile",
                "title": chunk["title"],
                "keywords": chunk["keywords"],
                "embedding_provider": "openai",
                "embedding_model": EMBEDDING_MODEL
            }

            supabase.table("documents").upsert(
                {
                    "source_id": SOURCE_ID,
                    "chunk_index": index,
                    "content": chunk["content"],
                    "embedding": embedding,
                    "metadata": metadata
                },
                on_conflict="source_id,chunk_index"
            ).execute()

            successful_chunks += 1

        except Exception as error:

            failed_chunks += 1

            print(
                f"Supabase insert failed for "
                f"{chunk['title']}: {error}"
            )

    # Remove outdated chunks only if every section
    # was successfully embedded and inserted.
    if failed_chunks == 0:

        try:

            (
                supabase.table("documents")
                .delete()
                .eq("source_id", SOURCE_ID)
                .gte(
                    "chunk_index",
                    len(prepared_chunks)
                )
                .execute()
            )

        except Exception as error:

            print(
                f"Old profile chunk cleanup failed: {error}"
            )

    else:

        print(
            "\nWARNING: Some sections failed. "
            "Old profile records were preserved."
        )

    print("\n" + "=" * 55)
    print("PROFILE INGESTION FINISHED")
    print("=" * 55)

    print(f"Total sections: {len(prepared_chunks)}")
    print(f"Successfully indexed: {successful_chunks}")
    print(f"Failed sections: {failed_chunks}")
    print(f"Source ID: {SOURCE_ID}")

    print("=" * 55)


if __name__ == "__main__":
    main()
