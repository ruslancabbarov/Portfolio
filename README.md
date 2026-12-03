# AI-Powered Portfolio & RAG Assistant

<p align="center">
  <strong>An intelligent portfolio platform powered by Retrieval-Augmented Generation (RAG)</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/OpenAI-Embeddings-412991?logo=openai" />
  <img src="https://img.shields.io/badge/Supabase-PostgreSQL%20%7C%20pgvector-3ECF8E?logo=supabase" />
  <img src="https://img.shields.io/badge/RAG-Enabled-purple" />
</p>

<p align="center">
  <a href="https://portfolio-backend-three-drab.vercel.app/">Live Portfolio</a> •
  <a href="https://github.com/ruslancabbarov">GitHub</a> •
  <a href="https://portfolio-1uj6.onrender.com">Backend API</a>
</p>

---

# 🇬🇧 English

## 1. Overview

The **AI-Powered Portfolio & RAG Assistant** is an intelligent portfolio platform designed to make professional information and project knowledge accessible through a conversational AI interface.

Instead of relying on predefined answers, the assistant retrieves relevant information from indexed GitHub repositories and generates responses using a Retrieval-Augmented Generation (RAG) architecture.

The system is designed to understand project-specific questions, maintain context across follow-up questions, and retrieve information from the most relevant repository.

### Key Features

- **AI-Powered Chatbot:** Answers questions using retrieved project information.
- **Retrieval-Augmented Generation:** Combines semantic search with LLM-based response generation.
- **GitHub Integration:** Automatically discovers and indexes public repositories.
- **Incremental Synchronization:** Detects new, modified, unchanged, and deleted files.
- **Project-Aware Retrieval:** Filters retrieved documents based on the identified repository.
- **Conversational Context:** Maintains project context across relevant follow-up questions.
- **Vector Search:** Uses PostgreSQL with pgvector for semantic retrieval.
- **Safe Synchronization:** Supports Dry Run mode to preview changes without modifying the database.

## 2. System Architecture

The application consists of three main layers:

1. **Frontend:** Portfolio website and interactive chatbot interface.
2. **Backend:** FastAPI application responsible for retrieval, context management, and response generation.
3. **Data Layer:** Supabase PostgreSQL database with pgvector for storing document chunks and embeddings.

### Architecture Flow

```mermaid
flowchart TD
    A[User] --> B[Portfolio Website]
    B --> C[Chat Interface]
    C --> D[FastAPI Backend]

    D --> E[Query Processing]
    E --> F[Project Detection]
    F --> G[Supabase Vector Database]

    G --> H[Relevant Document Retrieval]
    H --> I[Context Construction]
    I --> J[OpenAI LLM]

    J --> K[Generated Response]
    K --> L[Chat Interface]
    L --> A
```

## 3. RAG Pipeline

The chatbot follows a Retrieval-Augmented Generation workflow.

### Step 1 — Query Processing

The user's question is received by the FastAPI backend and processed before retrieval.

### Step 2 — Project Detection

The system identifies whether the question refers to a particular GitHub project.

For example:

- "Explain my Home Credit project."
- "Which machine learning model did I use?"
- "What about class imbalance?"

The system can retain the Home Credit project context when the user asks a relevant follow-up question.

If the user switches to another project, the retrieval target changes accordingly.

### Step 3 — Semantic Retrieval

The query is converted into an embedding and compared with stored document embeddings.

Supabase pgvector is used to retrieve semantically relevant chunks.

When a project is identified, retrieval is restricted using repository metadata.

### Step 4 — Context Construction

Relevant document chunks are combined into a context that is passed to the language model.

### Step 5 — Response Generation

The language model generates an answer based on the retrieved context.

If sufficient information cannot be found in the indexed sources, the assistant returns a predefined no-information response rather than inventing project details.

## 4. GitHub Knowledge Ingestion Pipeline

The project includes a dedicated GitHub ingestion system that transforms repository documentation into searchable knowledge.

### Supported File Types

- Markdown (`.md`)
- Jupyter Notebook (`.ipynb`)

The ingestion process extracts readable content from notebooks, including Markdown cells, code cells, and selected text outputs.

### Synchronization Flow

```mermaid
flowchart TD
    A[GitHub API] --> B[Discover Public Repositories]
    B --> C[Retrieve Repository File Trees]
    C --> D[Filter Supported Files]
    D --> E[Download and Extract Content]
    E --> F[Split Documents into Chunks]
    F --> G[Calculate SHA-256 Hashes]

    G --> H{Content Changed?}

    H -->|No| I[Skip Unchanged File]
    H -->|Yes| J[Generate OpenAI Embeddings]

    J --> K[Upsert Chunks into Supabase]
    K --> L[Remove Obsolete Chunks]

    I --> M[Repository Cleanup]
    L --> M
    M --> N[Synchronization Report]
```

### Incremental Synchronization

The ingestion system avoids unnecessary embedding generation.

It uses SHA-256 content hashes to identify whether a document has changed.

| Scenario | System behavior |
|---|---|
| New file | Generates embeddings and stores chunks |
| Modified file | Re-generates embeddings and updates chunks |
| Unchanged file | Skips processing |
| Deleted file | Removes obsolete document chunks |
| Deleted repository | Removes associated indexed sources |

### Dry Run Mode

A safety mechanism is implemented to preview synchronization operations.

When `DRY_RUN=true`:

- No OpenAI embeddings are generated.
- No new database records are written.
- No existing records are deleted.
- Synchronization statistics are displayed.

This makes it possible to inspect potential changes before executing a live synchronization.

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, FastAPI |
| AI / LLM | OpenAI API |
| Embeddings | text-embedding-3-small |
| Vector Database | Supabase, PostgreSQL, pgvector |
| Data Processing | Python, JSON, Hashlib |
| Data Sources | GitHub REST API |
| Deployment | Vercel, Render |
| Version Control | Git, GitHub |
| Automation | GitHub Actions |

## 6. Project Structure

```text
Portfolio/
│
├── assets/
│   └── js/
│       └── chat.js
│
├── backend/
│   ├── main.py
│   ├── rag.py
│   ├── github_ingest.py
│   ├── supabase_db.py
│   └── requirements.txt
│
├── .github/
│   └── workflows/
│       └── github-rag-sync.yml
│
├── index.html
├── README.md
└── .gitignore
```

*The structure above highlights the main application and RAG components.*

## 7. Installation & Setup

### Prerequisites

- Python 3.11+
- Git
- OpenAI API key
- Supabase project with pgvector enabled
- GitHub account

### Clone the Repository

```bash
git clone https://github.com/ruslancabbarov/Portfolio.git
cd Portfolio
```

### Set Up the Backend

```bash
cd backend

python -m venv .venv
```

Activate the virtual environment:

**Windows:**

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file inside the `backend` directory:

```env
OPENAI_API_KEY=your_openai_api_key

SUPABASE_URL=your_supabase_url
SUPABASE_SECRET_KEY=your_supabase_secret_key

GITHUB_USERNAME=your_github_username
GITHUB_TOKEN=your_github_token

DRY_RUN=true

ALLOWED_ORIGINS=http://localhost:5500,https://your-frontend-domain.com
```

**Security:** Never commit `.env` files, API keys, or database secrets to GitHub.

### Run the Backend

```bash
python -m uvicorn main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

Run the frontend using a local development server.

## 8. GitHub Actions Automation

The project includes a manually triggered GitHub Actions workflow for synchronizing GitHub repositories with the RAG database.

The workflow:

1. Checks out the repository.
2. Sets up Python.
3. Installs dependencies.
4. Reads the required GitHub Secrets.
5. Executes the GitHub ingestion script.
6. Synchronizes repository knowledge with Supabase.

Required GitHub repository secrets:

- `OPENAI_API_KEY`
- `SUPABASE_URL`
- `SUPABASE_SECRET_KEY`

The workflow is configured for live synchronization. It should only be triggered after reviewing the intended changes.

## 9. Design Principles

The system follows several important engineering principles:

- **Grounded Generation:** Responses should be based on retrieved information.
- **Incremental Processing:** Avoid unnecessary API calls and database operations.
- **Context Awareness:** Maintain relevant conversational context.
- **Data Integrity:** Prevent accidental deletion during synchronization.
- **Modularity:** Separate retrieval, ingestion, database, and API responsibilities.
- **Scalability:** Keep the architecture extensible for additional data sources and projects.

## 10. Future Improvements

Potential areas for further development:

- Retrieval evaluation and relevance benchmarking.
- Hybrid search combining vector and keyword retrieval.
- Reranking for improved retrieval precision.
- Better conversation memory and context management.
- RAG observability and performance monitoring.
- Support for additional document formats.
- Automated synchronization scheduling.

---

# 🇦🇿 Azərbaycan dili

## 1. Layihə haqqında

**AI-Powered Portfolio & RAG Assistant** — şəxsi portfolio məlumatlarını və GitHub layihələrini süni intellekt vasitəsilə əlçatan edən interaktiv platformadır.

Sistem əvvəlcədən hazırlanmış cavablardan asılı deyil. Bunun əvəzinə, GitHub repozitoriyalarında indekslənmiş məlumatları axtarır, uyğun mənbələri tapır və Retrieval-Augmented Generation (RAG) arxitekturasından istifadə edərək cavab yaradır.

Əsas məqsəd istifadəçinin layihələr haqqında təbii dildə suallar verməsi və konkret mənbələrə əsaslanan cavablar almasıdır.

### Əsas funksionallıqlar

- **AI Chatbot:** Layihələr haqqında sualları cavablandırır.
- **RAG Arxitekturası:** Semantik axtarışı LLM əsaslı cavab generasiyası ilə birləşdirir.
- **GitHub İnteqrasiyası:** Açıq repozitoriyaları avtomatik aşkar edir və indeksləyir.
- **Incremental Synchronization:** Yeni, dəyişdirilmiş, dəyişməz və silinmiş faylları müəyyən edir.
- **Project-Aware Retrieval:** Sualın aid olduğu layihəyə uyğun məlumatları axtarır.
- **Conversation Context:** Əlaqəli əlavə suallarda əvvəlki layihə kontekstini saxlayır.
- **Vector Search:** Semantik axtarış üçün PostgreSQL və pgvector istifadə edir.
- **Dry Run Mode:** Verilənlər bazasını dəyişmədən sinxronizasiya nəticələrini yoxlamağa imkan verir.

## 2. Sistem arxitekturası

Platforma üç əsas qatdan ibarətdir:

1. **Frontend:** Portfolio saytı və interaktiv chatbot interfeysi.
2. **Backend:** Məlumatların axtarışı, kontekstin idarə edilməsi və cavabların yaradılmasına cavabdeh FastAPI tətbiqi.
3. **Data Layer:** Sənəd parçalarının və embedding-lərin saxlanıldığı Supabase PostgreSQL və pgvector.

### Sistem necə işləyir?

İstifadəçi sualını portfolio saytındakı chatbot-a daxil edir.

Backend sualı emal edir, uyğun layihəni müəyyənləşdirir və Supabase-də semantik axtarış aparır.

Tapılan məlumatlar kontekstə əlavə olunur və OpenAI modelinə ötürülür.

Model həmin məlumatlara əsaslanaraq cavab yaradır və nəticə istifadəçiyə qaytarılır.

## 3. RAG Pipeline — Məlumatların axtarışı və cavablandırılması

### Addım 1 — Sualın emalı

İstifadəçinin sualı FastAPI backend-ə ötürülür və retrieval mərhələsinə hazırlanır.

### Addım 2 — Layihənin müəyyən edilməsi

Sistem sualın hansı GitHub layihəsinə aid olduğunu müəyyənləşdirir.

Məsələn:

- "Home Credit layihəmi izah et."
- "Hansı Machine Learning modelindən istifadə etmişəm?"
- "Class imbalance problemini necə həll etmişəm?"

Əgər istifadəçi eyni layihə haqqında əlavə sual verirsə, sistem əvvəlki konteksti qoruyur.

Başqa layihəyə keçid olduqda isə axtarış hədəfi dəyişir.

### Addım 3 — Semantik axtarış

İstifadəçinin sualı embedding formasına çevrilir.

Bu embedding Supabase pgvector-də saxlanılan sənəd embedding-ləri ilə müqayisə edilir.

Uyğun layihə müəyyən edildikdə axtarış həmin repozitoriyanın məlumatları ilə məhdudlaşdırılır.

### Addım 4 — Kontekstin yaradılması

Axtarış nəticəsində tapılan uyğun sənəd parçaları birləşdirilir və dil modelinə ötürüləcək kontekst formalaşdırılır.

### Addım 5 — Cavabın generasiyası

OpenAI modeli tapılmış məlumatlardan istifadə edərək cavab yaradır.

İndekslənmiş mənbələrdə kifayət qədər məlumat olmadıqda sistem uydurma cavab vermək əvəzinə əvvəlcədən müəyyən edilmiş məlumat çatışmazlığı mesajını qaytarır.

## 4. GitHub Knowledge Ingestion Pipeline

Layihədə GitHub repozitoriyalarını avtomatik olaraq axtarıla bilən bilik bazasına çevirən ayrıca ingestion sistemi mövcuddur.

### Dəstəklənən fayl formatları

- Markdown (`.md`)
- Jupyter Notebook (`.ipynb`)

Notebook fayllarından Markdown cell-lər, kod cell-lər və müəyyən mətn nəticələri çıxarılır.

### Sinxronizasiya prosesi

Sistem GitHub API vasitəsilə açıq repozitoriyaları tapır, uyğun faylları seçir, məzmunu çıxarır və mətnləri kiçik hissələrə — chunks — bölür.

Hər chunk üçün SHA-256 hash hesablanır.

Bu hash vasitəsilə faylın dəyişib-dəyişmədiyi müəyyən olunur.

Beləliklə, dəyişməyən fayllar yenidən embedding prosesinə göndərilmir.

### Dry Run — Təhlükəsiz test rejimi

Bu rejim real sinxronizasiyadan əvvəl dəyişiklikləri yoxlamaq üçün nəzərdə tutulub.

`DRY_RUN=true` olduqda:

- OpenAI embedding API çağırışları edilmir.
- Supabase-ə yeni məlumat yazılmır.
- Mövcud məlumatlar silinmir.
- Sinxronizasiya statistikası göstərilir.

Bu mexanizm verilənlər bazasının təhlükəsizliyini qorumağa kömək edir.

## 5. İstifadə olunan texnologiyalar

| Texnologiya | İstifadə məqsədi |
|---|---|
| Python | Əsas proqramlaşdırma dili |
| FastAPI | Backend və API |
| OpenAI API | AI cavablarının yaradılması |
| text-embedding-3-small | Mətn embedding-ləri |
| Supabase | Verilənlər bazası |
| PostgreSQL | Məlumatların saxlanması |
| pgvector | Semantik vektor axtarışı |
| GitHub API | Repozitoriyaların əldə edilməsi |
| JavaScript | Chatbot frontend |
| Vercel | Frontend deployment |
| Render | Backend deployment |
| GitHub Actions | Avtomatlaşdırılmış sinxronizasiya |

## 6. Gələcək inkişaf istiqamətləri

- Retrieval keyfiyyətinin ölçülməsi və qiymətləndirilməsi.
- Hybrid Search — semantik və keyword axtarışının birləşdirilməsi.
- Reranking mexanizminin əlavə edilməsi.
- Conversation Memory sisteminin təkmilləşdirilməsi.
- RAG performansının monitorinqi.
- Yeni sənəd formatlarının dəstəklənməsi.
- Avtomatik periodik sinxronizasiya.

---

<p align="center">
  <strong>Built with Python, FastAPI, OpenAI and Supabase.</strong>
  <br/>
  <sub>Designed to make project knowledge accessible through AI.</sub>
</p>

<p align="center">
  © 2026 Ruslan Cabbarov
</p>
