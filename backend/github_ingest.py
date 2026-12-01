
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
# ENVIRONMENT
# ==========================================

load_dotenv()


# ==========================================
# CONFIGURATION
# ==========================================

GITHUB_USERNAME = os.getenv("GITHUB_USERNAME", "ruslancabbarov")
GITHUB_API = "https://api.github.com"

# OpenAI embeddings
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


# ==========================================
# GITHUB API
# ==========================================

def github_get(url: str, raw: bool = False):

    headers = {
        "User-Agent": "Portfolio-RAG-Assistant",
        "Accept": (
            "application/vnd.github.raw+json"
            if raw else
            "application/vnd.github+json"
        )
    }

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
            f"?per_page=100&page={page}&type=owner&sort=updated"
        )

        batch = github_get(url)

        if not batch:
            break

        repositories.extend(
            repo for repo in batch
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
        print(
            "Warning: GitHub tree is truncated:",
            repo["full_name"]
        )

    return result.get("tree", []), branch


def download_repository_file(
    repo_name: str,
    branch: str,
    path: str
):

    encoded_path = quote(path, safe="/")

    url = (
        f"https://raw.githubusercontent.com/"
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
                    "\n",
                    0,
                    max_chars
                )

                if split_position < max_chars // 2:
                    split_position = remaining.rfind(
                        " ",
                        0,
                        max_chars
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
            if current else paragraph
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
    """
    Extract Markdown, code and text outputs
    from a Jupyter Notebook.

    Empty notebook files are safely skipped.
    """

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
                f"MARKDOWN CELL {index}:\n{source[:MAX_CELL_CHARS]}"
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
            "OPENAI_API_KEY is missing from environment variables."
        )

    return OpenAI(
        api_key=api_key,
        timeout=60,
        max_retries=0
    )


def create_embedding(client: OpenAI, text: str):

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
    Creates an OpenAI embedding with retries.

    Returns:
        embeddings: list of (text, embedding)
        failed: whether embedding failed
    """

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
                    f"OpenAI embedding error "
                    f"({attempt + 1}/{MAX_RETRIES}): {error}"
                )

                print(f"Retrying in {delay} seconds...")
                time.sleep(delay)

            else:

                print(
                    f"OpenAI embedding failed after "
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

        try:

            raw_content = download_repository_file(
                repo_name,
                branch,
                path
            )

            if not raw_content or not raw_content.strip():
                print(
                    f"Empty file detected. Skipping: {path}"
                )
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
                print(
                    f"No readable text. Skipping: {path}"
                )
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

            documents.append(
                {
                    "path": path,
                    "type": document_type,
                    "text": document_text,
                    "title": f"{repo_name} - {path}"
                }
            )

        except Exception as error:

            print(
                f"File processing failed: {path}: {error}"
            )

            raise

    return documents, repo_url, language, topics


# ==========================================
# SUPABASE INGESTION
# ==========================================

def main():

    print("=" * 55)
    print("GITHUB NOTEBOOK + README RAG INGESTION")
    print("Embedding provider: OpenAI")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Embedding dimensions: {EMBEDDING_DIMENSIONS}")
    print("=" * 55)

    print("\nFetching GitHub repositories...")

    repositories = get_repositories()

    print(f"Repositories found: {len(repositories)}")

    if not repositories:
        print("No public repositories found. Nothing to ingest.")
        return

    embedding_client = get_embedding_client()
    supabase = get_supabase_client()

    total_chunks = 0
    failed_chunks = 0
    processed_repositories = 0

    for repo in repositories:

        repo_name = repo["full_name"]
        source_id = f"github:{repo_name}"

        print("\n" + "=" * 55)
        print(f"Processing repository: {repo_name}")
        print("=" * 55)

        try:

            documents, repo_url, language, topics = (
                create_repository_documents(repo)
            )

        except Exception as error:

            failed_chunks += 1

            print(
                f"Repository download failed: {error}"
            )

            print(
                "Existing database records preserved."
            )

            continue

        if not documents:

            print(
                "No documents found. Existing records preserved."
            )

            continue

        successful_chunk_index = 0
        repository_failed = False

        for document in documents:

            chunks = split_into_chunks(document["text"])

            for chunk_index, chunk in enumerate(chunks):

                content = (
                    f"GitHub Project: {repo_name}\n"
                    f"File: {document['path']}\n"
                    f"Content:\n{chunk}"
                )

                embedding_results, embedding_failed = (
                    create_embedding_safely(
                        embedding_client,
                        content
                    )
                )

                if embedding_failed:
                    failed_chunks += 1
                    repository_failed = True

                if not embedding_results:

                    print(
                        f"Failed to embed: "
                        f"{document['path']} "
                        f"(chunk {chunk_index})"
                    )

                    continue

                for processed_text, embedding in embedding_results:

                    current_index = successful_chunk_index

                    metadata = {
                        "source": "github",
                        "title": document["title"],
                        "repository": repo_name,
                        "repository_url": repo_url,
                        "file_path": document["path"],
                        "document_type": document["type"],
                        "language": language,
                        "topics": topics,
                        "embedding_provider": "openai",
                        "embedding_model": EMBEDDING_MODEL
                    }

                    try:

                        supabase.table("documents").upsert(
                            {
                                "source_id": source_id,
                                "chunk_index": current_index,
                                "content": processed_text,
                                "embedding": embedding,
                                "metadata": metadata
                            },
                            on_conflict="source_id,chunk_index"
                        ).execute()

                        successful_chunk_index += 1
                        total_chunks += 1

                    except Exception as error:

                        failed_chunks += 1
                        repository_failed = True

                        print(
                            f"Supabase insert failed: "
                            f"{document['path']}: {error}"
                        )

        # Delete outdated chunks only if the repository
        # was processed completely without errors.
        if not repository_failed:

            try:

                (
                    supabase.table("documents")
                    .delete()
                    .eq("source_id", source_id)
                    .gte(
                        "chunk_index",
                        successful_chunk_index
                    )
                    .execute()
                )

            except Exception as error:

                failed_chunks += 1

                print(
                    f"Old chunk cleanup failed: {error}"
                )

        else:

            print(
                "WARNING: Some chunks failed. "
                "Old records were preserved."
            )

        processed_repositories += 1

        print(
            f"Successfully indexed: "
            f"{successful_chunk_index} chunks"
        )

    print("\n" + "=" * 55)
    print("GITHUB INGESTION COMPLETED")
    print("=" * 55)

    print(f"Repositories found: {len(repositories)}")
    print(f"Repositories processed: {processed_repositories}")
    print(f"Successful chunks: {total_chunks}")
    print(f"Failed chunks: {failed_chunks}")
    print("=" * 55)


if __name__ == "__main__":
    main()
