
import hashlib
import json
import os
import re
import time
from urllib.request import Request, urlopen
from urllib.parse import quote

from dotenv import load_dotenv
from openai import OpenAI
from supabase_db import get_supabase_client


# ==========================================
# ENVIRONMENT & CONFIGURATION
# ==========================================

load_dotenv()

GITHUB_USERNAME = os.getenv(
    "GITHUB_USERNAME",
    "ruslancabbarov"
)

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

GITHUB_API = "https://api.github.com"

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

MAX_CHUNK_CHARS = 2500
MAX_RETRIES = 3
RETRY_DELAY = 2

MAX_NOTEBOOK_CELLS = 300
MAX_CELL_CHARS = 5000
MAX_OUTPUT_CHARS = 2000

EXCLUDED_PATHS = (
    "node_modules/",
    ".git/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "dist/",
    "build/",
)

ALLOWED_EXTENSIONS = (
    ".ipynb",
    ".md",
)

SUPABASE_BATCH_SIZE = 100

# ==========================================
# SAFE TEST MODE
# ==========================================

DRY_RUN = (
    os.getenv("DRY_RUN", "true").strip().lower()
    in ("true", "1", "yes", "on")
)

SYNC_STATS = {
    "repositories": 0,
    "files_discovered": 0,
    "unchanged_files": 0,
    "new_or_changed_files": 0,
    "chunks_to_embed": 0,
    "stale_file_sources": 0,
    "deleted_repositories": 0,
}


# ==========================================
# GITHUB API
# ==========================================

def github_get(url: str, raw: bool = False):

    headers = {
        "User-Agent": "Portfolio-RAG-Assistant",
        "Accept": (
            "application/vnd.github.raw+json"
            if raw
            else "application/vnd.github+json"
        )
    }

    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    request = Request(url, headers=headers)

    with urlopen(request, timeout=40) as response:
        data = response.read()

    if raw:
        return data.decode("utf-8", errors="replace")

    return json.loads(data.decode("utf-8"))


def get_repositories():

    repositories = []
    page = 1

    while True:

        url = (
            f"{GITHUB_API}/users/{GITHUB_USERNAME}/repos"
            f"?per_page=100&page={page}"
            f"&type=owner&sort=updated"
        )

        batch = github_get(url)

        if not batch:
            break

        repositories.extend(
            repo
            for repo in batch
            if not repo.get("private", True)
        )

        page += 1

    return repositories


def get_repository_tree(repo: dict):

    branch = repo.get("default_branch") or "main"

    url = (
        f"{GITHUB_API}/repos/{repo['full_name']}"
        f"/git/trees/{quote(branch, safe='')}?recursive=1"
    )

    result = github_get(url)

    if result.get("truncated"):
        raise RuntimeError(
            f"GitHub tree is truncated: {repo['full_name']}"
        )

    return result.get("tree", []), branch


def download_repository_file(
    repo_name: str,
    branch: str,
    path: str
):

    encoded_path = quote(path, safe="/")

    url = (
        "https://raw.githubusercontent.com/"
        f"{repo_name}/{quote(branch, safe='')}/{encoded_path}"
    )

    return github_get(url, raw=True)


# ==========================================
# TEXT PROCESSING
# ==========================================

def clean_text(text: str) -> str:

    text = text.replace("\x00", "")

    text = re.sub(
        r"[\x01-\x08\x0b\x0c\x0e-\x1f]",
        "",
        text
    )

    return text.strip()


def split_into_chunks(
    text: str,
    max_chars: int = MAX_CHUNK_CHARS
):

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        if len(paragraph) > max_chars:

            if current:
                chunks.append(current)
                current = ""

            remaining = paragraph

            while len(remaining) > max_chars:

                split_position = remaining.rfind(
                    "\n", 0, max_chars
                )

                if split_position < max_chars // 2:
                    split_position = remaining.rfind(
                        " ", 0, max_chars
                    )

                if split_position < max_chars // 2:
                    split_position = max_chars

                chunks.append(
                    remaining[:split_position].strip()
                )

                remaining = remaining[split_position:].strip()

            if remaining:
                current = remaining

            continue

        candidate = (
            current + "\n\n" + paragraph
            if current
            else paragraph
        )

        if len(candidate) <= max_chars:
            current = candidate

        else:

            if current:
                chunks.append(current)

            current = paragraph

    if current:
        chunks.append(current)

    return [
        chunk for chunk in chunks
        if chunk.strip()
    ]


# ==========================================
# JUPYTER NOTEBOOK PROCESSING
# ==========================================

def extract_notebook_text(notebook_json: str) -> str:

    if not notebook_json or not notebook_json.strip():
        print("Empty notebook detected. Skipping.")
        return ""

    try:
        notebook = json.loads(notebook_json)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid notebook JSON: {error}"
        ) from error

    if not isinstance(notebook, dict):
        raise ValueError(
            "Notebook JSON must contain an object."
        )

    cells = notebook.get("cells", [])

    if not isinstance(cells, list):
        raise ValueError(
            "Notebook cells must be a list."
        )

    extracted = []

    for index, cell in enumerate(
        cells[:MAX_NOTEBOOK_CELLS]
    ):

        if not isinstance(cell, dict):
            continue

        cell_type = cell.get("cell_type", "")
        source = cell.get("source", "")

        if isinstance(source, list):
            source = "".join(source)

        source = clean_text(str(source))

        if not source:
            continue

        if cell_type == "markdown":

            extracted.append(
                f"MARKDOWN CELL {index}:\n"
                f"{source[:MAX_CELL_CHARS]}"
            )

        elif cell_type == "code":

            extracted.append(
                f"CODE CELL {index}:\n"
                f"{source[:MAX_CELL_CHARS]}"
            )

            outputs = cell.get("outputs", [])

            if not isinstance(outputs, list):
                continue

            for output in outputs:

                if not isinstance(output, dict):
                    continue

                output_type = output.get("output_type")

                if output_type == "stream":

                    output_text = output.get("text", "")

                    if isinstance(output_text, list):
                        output_text = "".join(output_text)

                    output_text = clean_text(str(output_text))

                    if output_text:
                        extracted.append(
                            f"OUTPUT:\n"
                            f"{output_text[:MAX_OUTPUT_CHARS]}"
                        )

                elif output_type in (
                    "display_data",
                    "execute_result"
                ):

                    data = output.get("data", {})

                    if not isinstance(data, dict):
                        continue

                    output_text = (
                        data.get("text/plain")
                        or data.get("text/markdown")
                        or ""
                    )

                    if isinstance(output_text, list):
                        output_text = "".join(output_text)

                    output_text = clean_text(str(output_text))

                    if output_text:
                        extracted.append(
                            f"NOTEBOOK RESULT:\n"
                            f"{output_text[:MAX_OUTPUT_CHARS]}"
                        )

                elif output_type == "error":

                    error_name = output.get("ename", "")
                    error_value = output.get("evalue", "")

                    if error_name or error_value:
                        extracted.append(
                            f"EXECUTION ERROR: "
                            f"{error_name}: {error_value}"
                        )

    return "\n\n".join(extracted)


# ==========================================
# FILE DISCOVERY
# ==========================================

def is_allowed_file(path: str) -> bool:

    path_lower = path.lower()

    if any(
        excluded in path_lower
        for excluded in EXCLUDED_PATHS
    ):
        return False

    if not path_lower.endswith(ALLOWED_EXTENSIONS):
        return False

    filename = path_lower.split("/")[-1]

    if filename in (
        "license.md",
        "changelog.md",
        "code_of_conduct.md",
    ):
        return False

    return True


def discover_project_files(tree: list):

    files = []

    for item in tree:

        if item.get("type") != "blob":
            continue

        path = item.get("path", "")

        if not is_allowed_file(path):
            continue

        files.append(item)

    files.sort(
        key=lambda item: (
            0 if item["path"].lower().split("/")[-1].startswith("readme")
            else 1,
            item["path"].lower()
        )
    )

    return files


# ==========================================
# OPENAI EMBEDDINGS
# ==========================================

def get_embedding_client():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing."
        )

    return OpenAI(
        api_key=api_key,
        timeout=60,
        max_retries=0
    )


def create_embedding(
    client: OpenAI,
    text: str
):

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

    text = clean_text(text)

    if not text:
        return [], False

    for attempt in range(MAX_RETRIES):

        try:

            embedding = create_embedding(
                client,
                text
            )

            return [(text, embedding)], False

        except Exception as error:

            if attempt < MAX_RETRIES - 1:

                delay = RETRY_DELAY * (attempt + 1)

                print(
                    f"Embedding error "
                    f"({attempt + 1}/{MAX_RETRIES}): {error}"
                )

                time.sleep(delay)

            else:

                print(
                    f"Embedding failed after "
                    f"{MAX_RETRIES} attempts: {error}"
                )

                return [], True

    return [], True


# ==========================================
# DOCUMENT CREATION
# ==========================================

def create_repository_documents(repo: dict):

    repo_name = repo["full_name"]
    description = repo.get("description") or ""
    language = repo.get("language") or "Not specified"
    topics = repo.get("topics") or []
    repo_url = repo.get("html_url") or ""

    tree, branch = get_repository_tree(repo)
    files = discover_project_files(tree)

    print(
        f"Discovered {len(files)} documentation/notebook files."
    )

    documents = []

    for file_info in files:

        path = file_info["path"]

        print(f"Reading: {path}")

        raw_content = download_repository_file(
            repo_name,
            branch,
            path
        )

        if not raw_content or not raw_content.strip():
            print(f"Empty file: {path}")
            continue

        if path.lower().endswith(".ipynb"):

            extracted = extract_notebook_text(raw_content)
            document_type = "notebook"

        else:

            extracted = clean_text(raw_content)

            document_type = (
                "readme"
                if path.lower().split("/")[-1].startswith("readme")
                else "markdown"
            )

        if not extracted:
            print(f"No readable text: {path}")
            continue

        document_text = f"""
Project: {repo_name}

Description: {description}

Main language: {language}

Topics: {", ".join(topics)}

Repository URL: {repo_url}

File: {path}

Document type: {document_type}

Content:

{extracted}
""".strip()

        documents.append({
            "path": path,
            "type": document_type,
            "text": document_text,
            "title": f"{repo_name} - {path}"
        })

    return documents, repo_url, language, topics


# ==========================================
# HASHING & SUPABASE HELPERS
# ==========================================

def calculate_hash(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def get_existing_chunks(
    supabase,
    source_id: str
):

    result = (
        supabase.table("documents")
        .select("chunk_index,content_hash")
        .eq("source_id", source_id)
        .order("chunk_index")
        .execute()
    )

    return {
        row["chunk_index"]: row.get("content_hash")
        for row in (result.data or [])
    }


def delete_source(
    supabase,
    source_id: str
):

    if DRY_RUN:
        print(
            f"[DRY RUN] Would delete source: {source_id}"
        )
        return

    (
        supabase.table("documents")
        .delete()
        .eq("source_id", source_id)
        .execute()
    )


def get_repository_source_ids(
    supabase,
    repo_name: str
):

    prefix = f"github:{repo_name}:"
    source_ids = set()
    offset = 0
    page_size = 500

    while True:

        result = (
            supabase.table("documents")
            .select("source_id")
            .like("source_id", prefix + "%")
            .range(offset, offset + page_size - 1)
            .execute()
        )

        rows = result.data or []

        for row in rows:
            source_ids.add(row["source_id"])

        if len(rows) < page_size:
            break

        offset += page_size

    return source_ids


def get_all_github_rows(supabase):

    rows = []
    offset = 0
    page_size = 500

    while True:

        result = (
            supabase.table("documents")
            .select("source_id,metadata")
            .like("source_id", "github:%")
            .range(offset, offset + page_size - 1)
            .execute()
        )

        batch = result.data or []
        rows.extend(batch)

        if len(batch) < page_size:
            break

        offset += page_size

    return rows


def repository_from_source_id(source_id: str):

    if not source_id.startswith("github:"):
        return None

    parts = source_id.split(":", 2)

    if len(parts) < 2:
        return None

    repository = parts[1]

    if "/" not in repository:
        return None

    return repository



def delete_repository(
    supabase,
    repo_name: str
):

    if DRY_RUN:
        print(
            f"[DRY RUN] Would delete repository: {repo_name}"
        )
        return

    # Remove legacy repository-level source.
    delete_source(
        supabase,
        f"github:{repo_name}"
    )

    # Remove all file-level sources.
    source_ids = get_repository_source_ids(
        supabase,
        repo_name
    )

    for source_id in source_ids:
        delete_source(supabase, source_id)



# ==========================================
# INCREMENTAL FILE SYNCHRONIZATION
# ==========================================

def sync_file(
    supabase,
    embedding_client,
    repo: dict,
    document: dict,
    repo_url: str,
    language: str,
    topics: list
):

    repo_name = repo["full_name"]
    path = document["path"]

    source_id = f"github:{repo_name}:{path}"

    chunks = split_into_chunks(document["text"])

    prepared_chunks = []

    for index, chunk in enumerate(chunks):

        content = (
            f"GitHub Project: {repo_name}\n"
            f"File: {path}\n"
            f"Content:\n{chunk}"
        )

        prepared_chunks.append({
            "index": index,
            "content": content,
            "hash": calculate_hash(content)
        })

    existing = get_existing_chunks(
        supabase,
        source_id
    )

    # Skip unchanged files.
    if (
        len(existing) == len(prepared_chunks)
        and all(
            existing.get(item["index"]) == item["hash"]
            for item in prepared_chunks
        )
    ):

        print(f"UNCHANGED: {path}")
        SYNC_STATS["unchanged_files"] += 1

        return source_id

    print(f"NEW OR CHANGED: {path}")

    SYNC_STATS["new_or_changed_files"] += 1
    SYNC_STATS["chunks_to_embed"] += len(prepared_chunks)

    # ======================================
    # DRY RUN: NO EMBEDDINGS, NO WRITES
    # ======================================

    if DRY_RUN:

        print(
            f"[DRY RUN] Would generate embeddings for "
            f"{len(prepared_chunks)} chunks: {path}"
        )

        return source_id

    # ======================================
    # REAL SYNCHRONIZATION
    # ======================================

    rows_to_save = []

    for item in prepared_chunks:

        embedding_results, failed = create_embedding_safely(
            embedding_client,
            item["content"]
        )

        if failed or not embedding_results:
            raise RuntimeError(
                f"Embedding failed: {repo_name}/{path}"
            )

        _, vector = embedding_results[0]

        metadata = {
            "source": "github",
            "title": document["title"],
            "repository": repo_name,
            "repository_url": repo_url,
            "file_path": path,
            "document_type": document["type"],
            "language": language,
            "topics": topics,
            "embedding_provider": "openai",
            "embedding_model": EMBEDDING_MODEL
        }

        rows_to_save.append({
            "source_id": source_id,
            "chunk_index": item["index"],
            "content": item["content"],
            "content_hash": item["hash"],
            "embedding": vector,
            "metadata": metadata
        })

    # Upsert new chunks.
    for start in range(0, len(rows_to_save), SUPABASE_BATCH_SIZE):

        batch = rows_to_save[
            start:start + SUPABASE_BATCH_SIZE
        ]

        (
            supabase.table("documents")
            .upsert(
                batch,
                on_conflict="source_id,chunk_index"
            )
            .execute()
        )

    # Remove obsolete trailing chunks.
    (
        supabase.table("documents")
        .delete()
        .eq("source_id", source_id)
        .gte("chunk_index", len(rows_to_save))
        .execute()
    )

    print(
        f"UPDATED: {path} "
        f"({len(rows_to_save)} chunks)"
    )

    return source_id


# ==========================================
# REPOSITORY SYNCHRONIZATION
# ==========================================

def sync_repository(
    supabase,
    embedding_client,
    repo: dict
):

    repo_name = repo["full_name"]
    legacy_source_id = f"github:{repo_name}"

    documents, repo_url, language, topics = (
        create_repository_documents(repo)
    )

    desired_source_ids = set()

    print(f"Files discovered: {len(documents)}")

    SYNC_STATS["files_discovered"] += len(documents)

    # Process discovered files.
    for document in documents:

        source_id = sync_file(
            supabase,
            embedding_client,
            repo,
            document,
            repo_url,
            language,
            topics
        )

        desired_source_ids.add(source_id)

    # Check files that no longer exist on GitHub.
    existing_sources = get_repository_source_ids(
        supabase,
        repo_name
    )

    for old_source_id in existing_sources:

        if old_source_id not in desired_source_ids:

            print(f"DELETED FILE: {old_source_id}")

            SYNC_STATS["stale_file_sources"] += 1

            delete_source(
                supabase,
                old_source_id
            )

    # Remove old repository-level source.
    if DRY_RUN:
        print(
            f"[DRY RUN] Would check/remove legacy source: "
            f"{legacy_source_id}"
        )
    else:
        delete_source(
            supabase,
            legacy_source_id
        )

    print(f"Repository synchronized: {repo_name}")


# ==========================================
# MAIN SYNCHRONIZATION
# ==========================================

def main():

    print("=" * 60)
    print("GITHUB INCREMENTAL RAG SYNCHRONIZATION")
    print(f"GitHub user: {GITHUB_USERNAME}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"DRY RUN: {DRY_RUN}")
    print("=" * 60)

    if DRY_RUN:
        print(
            "\nSAFE TEST MODE ENABLED."
            "\nNo OpenAI embeddings will be generated."
            "\nNo Supabase records will be written or deleted."
        )

    print("\nFetching public repositories...")

    repositories = get_repositories()

    # Never perform cleanup if GitHub returned no repositories.
    if not repositories:
        raise RuntimeError(
            "No repositories returned. "
            "Global cleanup cancelled for safety."
        )

    SYNC_STATS["repositories"] = len(repositories)

    print(f"Repositories found: {len(repositories)}")

    # Supabase is needed for read-only comparison in dry-run.
    supabase = get_supabase_client()

    # OpenAI client is created only in real synchronization.
    embedding_client = None

    if not DRY_RUN:
        embedding_client = get_embedding_client()

    active_repositories = {
        repo["full_name"]
        for repo in repositories
    }

    failed_repositories = []

    for repo in repositories:

        repo_name = repo["full_name"]

        print("\n" + "=" * 60)
        print(f"SYNCING: {repo_name}")
        print("=" * 60)

        try:

            sync_repository(
                supabase,
                embedding_client,
                repo
            )

        except Exception as error:

            failed_repositories.append(repo_name)

            print(
                f"ERROR syncing {repo_name}: {error}"
            )

            print(
                "Repository cleanup will be skipped "
                "if any repository fails."
            )

    # ======================================
    # GLOBAL REPOSITORY CLEANUP
    # ======================================

    if not failed_repositories:

        print("\nChecking for deleted repositories...")

        existing_rows = get_all_github_rows(supabase)

        existing_repositories = set()

        for row in existing_rows:

            metadata = row.get("metadata") or {}

            repo_name = (
                metadata.get("repository")
                or repository_from_source_id(
                    row["source_id"]
                )
            )

            if repo_name:
                existing_repositories.add(repo_name)

        deleted_repositories = (
            existing_repositories - active_repositories
        )

        for deleted_repo in sorted(deleted_repositories):

            print(
                f"DELETED REPOSITORY: {deleted_repo}"
            )

            SYNC_STATS["deleted_repositories"] += 1

            delete_repository(
                supabase,
                deleted_repo
            )

    else:

        print(
            "\nGlobal cleanup skipped because "
            "some repositories failed."
        )

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n" + "=" * 60)
    print("SYNCHRONIZATION REPORT")
    print("=" * 60)

    print(
        f"Repositories found: "
        f"{SYNC_STATS['repositories']}"
    )

    print(
        f"Documentation files discovered: "
        f"{SYNC_STATS['files_discovered']}"
    )

    print(
        f"Unchanged files: "
        f"{SYNC_STATS['unchanged_files']}"
    )

    print(
        f"New or changed files: "
        f"{SYNC_STATS['new_or_changed_files']}"
    )

    print(
        f"Chunks requiring embeddings: "
        f"{SYNC_STATS['chunks_to_embed']}"
    )

    print(
        f"Stale file sources: "
        f"{SYNC_STATS['stale_file_sources']}"
    )

    print(
        f"Deleted repositories: "
        f"{SYNC_STATS['deleted_repositories']}"
    )

    print(
        f"Failed repositories: "
        f"{len(failed_repositories)}"
    )

    print("=" * 60)

    if DRY_RUN:
        print(
            "\nDRY RUN COMPLETED."
            "\nNo database changes were made."
            "\nNo embedding API calls were made."
        )
    else:
        print("\nLIVE SYNCHRONIZATION COMPLETED.")

    if failed_repositories:

        raise RuntimeError(
            "Some repositories failed: "
            + ", ".join(failed_repositories)
        )


if __name__ == "__main__":
    main()
