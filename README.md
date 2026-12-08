# 🧠 MemoryMesh

### Conflict-Aware Long-Term AI Memory

MemoryMesh helps AI systems remember useful facts over time. It checks new information against what is already known, keeps the source and time context attached, and handles updates without losing the past.

> **Remember what changed. Keep why it changed. Find what was true when it mattered.**

---

## What MemoryMesh does

Most memory systems follow a simple pattern: store, retrieve, generate. MemoryMesh adds the steps needed for dependable long-term memory:

- Extracts facts and relationship claims from natural language.
- Checks context such as production, development, projects, or regions.
- Tracks when facts became true and when their validity ended.
- Finds related memories with structured search and semantic similarity.
- Compares incoming facts with existing knowledge.
- Plans changes, validates the proposed result, and writes accepted facts transactionally.
- Keeps uncertain or conflicting information in a separate review queue.
- Preserves source provenance and historical memory records.

For example, if MemoryMesh first learns that Server A uses Python 3.10 and later accepts Python 3.12, the earlier version remains available in the timeline while the new version represents the current state.

## How a fact moves through MemoryMesh

```mermaid
flowchart LR
    A[Your statement] --> B[Extract facts and relationships]
    B --> C[Validate structure and evidence]
    C --> D[Create local embeddings]
    D --> E[Retrieve memories valid at the fact's start time]
    E --> F[Compare entity, attribute, context, values, and time]
    F --> G[Decide: ADD · REPLACE · RETAIN · HOLD]
    G --> H[Validate the proposed memory state]
    H --> I[Write accepted changes in PostgreSQL]
    G --> J[Save review-required information separately]
```

### Extraction choices

When `GEMINI_API_KEY` is configured, Gemini is tried first for structured extraction. The response is validated locally before it proceeds. If Gemini is not configured or extraction fails validation, MemoryMesh uses its rule-based extractor. Both paths preserve the same fact structure and source information.

The CLI reports whether a Gemini request started, returned, passed validation, or led to rule-based fallback. It also shows Gemini query-understanding and answer-generation events when those are used.

### Decisions at a glance

| Decision | What it means |
| --- | --- |
| **ADD** | Store a new accepted fact. |
| **REPLACE** | Store an accepted update and preserve the prior memory's history. |
| **RETAIN** | Keep the established memory when the incoming fact is consistent. |
| **HOLD / REVIEW** | Keep the incoming information separate for review; it does not become an active memory. |

## Run MemoryMesh with Docker Compose

Docker Compose starts PostgreSQL with pgvector, waits for its health check, applies the MemoryMesh migrations, and opens the interactive CLI. PostgreSQL data lives in a named volume and remains available across container restarts and `docker compose down`.

### 1. Configure the local environment

Copy the example file and edit `.env` in the project directory:

```powershell
Copy-Item .env.example .env
```

Set a local PostgreSQL password and, if you want Gemini extraction and responses, add your Gemini API key. `.env` is ignored by Git.

```dotenv
POSTGRES_DB=memorymesh
POSTGRES_USER=memorymesh
POSTGRES_PASSWORD=choose_a_local_password
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Leave `GEMINI_API_KEY` blank to use rule-based extraction.

### 2. Start the application

From PowerShell in the project directory:

```powershell
docker compose up --build
```

The interactive MemoryMesh dashboard appears in the terminal. To start the same containers again later:

```powershell
docker compose up
```

Press **Ctrl+C** to stop the interactive session. You can also run `docker compose down`; the named PostgreSQL volume is retained.

### 3. Explore the menu

The CLI provides:

1. **Add new information** — submit a natural-language fact and see its processing report.
2. **Ask Memory** — ask a current-state or historical question.
3. **Explore active memories** — browse confirmed memories with their context and sources.
4. **View a memory timeline** — inspect an entity and attribute over time.
5. **Review pending information** — read facts awaiting review.
6. **View activity history** — review the current CLI session.
7. **Exit** — return safely to the shell.

## Try a short walkthrough

Add these two statements through **Add new information**:

```text
Server A uses Python 3.10.
Server A uses Python 3.12.
```

MemoryMesh can show the replacement decision and preserve both records in the timeline. Then try:

```text
What Python version does Server A currently use?
What Python version did Server A use historically?
```

Facts with explicit contexts can coexist independently:

```text
Server B uses Python 3.12 in production.
Server B uses Python 3.10 in development.
```

Ask for each environment separately to see its corresponding memory.

## Time, context, and provenance

Each memory records its source and its validity interval:

- `valid_from` and `valid_until` describe when the fact is true in the world.
- `created_at` records when MemoryMesh received the source information.
- `recorded_at` records when the memory was persisted.
- `expired_at` records when MemoryMesh superseded a memory.
- `source_id` connects a fact to its source record; supporting sources are tracked separately.

Retrieval uses half-open validity intervals: a memory is valid at time `t` when `valid_from <= t` and `valid_until` is either unknown or later than `t`. This allows historical questions to retrieve facts that are no longer current.

Context is kept with each fact. A production fact and a development fact can therefore remain separate even when they describe the same property of the same entity.

## Embeddings and storage

- **PostgreSQL + pgvector** are the source of truth for memories, embeddings, provenance, reviews, and temporal relationships.
- **FastEmbed with ONNX Runtime CPU** creates local embeddings using `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Embeddings support semantic retrieval and are persisted with accepted memories.
- Accepted memory, source, embedding, replacement history, and graph records use the existing database transaction boundaries.
- Review-pending facts remain isolated from confirmed memories and normal retrieval.

The Compose setup caches the embedding model in the application image for local CPU inference.

## Install and run from Python

For local development, use Python 3.11 or newer. Install the project and runtime extras:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[retrieval,embeddings,gemini,dev]"
python -m spacy download en_core_web_sm
```

Set `MEMORYMESH_DATABASE_URL` in your shell to point to a PostgreSQL database with pgvector, then launch the CLI:

```powershell
$env:MEMORYMESH_DATABASE_URL = "postgresql://<user>:<password>@<host>:5432/<database>"
python -m memorymesh.cli
```

The database initialization applies the bundled migrations and checks the vector configuration at startup.

## Run the tests

```powershell
python -m pip install -e ".[retrieval,embeddings,gemini,dev]"
python -m pytest
```

Provider tests use mocked responses; they do not need a live Gemini API key.

## Project map

```text
memorymesh/
├── extraction/              # Gemini, rules, fact schemas, context, time, embeddings
├── retrieval/               # Entity, attribute, and semantic memory search
├── relationship_detection/  # Entity, context, value, and temporal comparisons
├── decision_support/        # Attribute decay and score calculation
├── consistency_validation/  # Proposed-state checks before execution
├── execution/               # Execution plan and memory writer adapter
├── database/                # PostgreSQL repositories, queries, and migrations
├── query_retrieval/         # Current, historical, context-aware read pipeline
├── schemas/                 # Source, memory, and relationship models
└── cli.py                   # Interactive terminal application

tests/                       # Extraction, retrieval, decision, persistence, and CLI tests
```

## Configuration reference

| Setting | Purpose |
| --- | --- |
| `POSTGRES_DB` | Database created by the Compose PostgreSQL service. |
| `POSTGRES_USER` | PostgreSQL user created by Compose. |
| `POSTGRES_PASSWORD` | Local PostgreSQL password. |
| `MEMORYMESH_DATABASE_URL` | PostgreSQL connection URL for direct Python runs. Compose sets this automatically for the app service. |
| `GEMINI_API_KEY` | Gemini Developer API key; leave blank for rule-based extraction. |
| `GEMINI_MODEL` | Gemini model used for extraction and query generation. |
| `FASTEMBED_CACHE_PATH` | Local embedding model cache directory; Compose configures this for the app. |

## Built for memory that changes

MemoryMesh treats memory as a timeline with context and provenance. New information is compared with existing knowledge, accepted changes are validated before they are written, and the history remains available for future questions.
