# MemoryMesh — Structured Extraction and Memory Retrieval

This repository implements structured fact extraction (Step 1) and active-memory candidate retrieval (Step 2). It sends unsupported or incomplete claims to manual review, and returns ranked candidates without resolving conflicts or changing stored memories.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

The existing Step 1 embedding model is `sentence-transformers/all-MiniLM-L6-v2`. Its model card specifies 384 output dimensions. `EmbeddingGenerator.output_dimension` reads the loaded model's actual dimension, and each generated vector is checked against it. The dimension is used when initializing pgvector; it is not independently hardcoded in the database layer.

`SourceRecord` assigns centralized default trust scores at construction: `direct_user` 0.95, `system_inference` 0.70, and `third_party` 0.50. Explicit scores are preserved and validated; unknown types remain unscored unless given an explicit value. Configure another mapping with `SourceRecord.configure_trust_policy(SourceTrustPolicy({...}))`. Trust is stored with the source in Step 6 and is not used for decay, ranking, or relationship detection.

Install the PostgreSQL and embedding extras with `python -m pip install -e ".[dev,retrieval,embeddings]"`. Configure the connection in your shell or secret manager; do not commit it:

```powershell
$env:MEMORYMESH_DATABASE_URL = "postgresql://<user>:<password>@<host>:5432/<database>"
```

Run the initial idempotent schema migration only after choosing the target database:

```python
from memorymesh.database.connection import PostgresConnection
from memorymesh.extraction.embedding_generator import EmbeddingGenerator

embedder = EmbeddingGenerator()
database = PostgresConnection()
print(database.initialize(embedder.output_dimension))
```

`initialize()` creates the pgvector extension if permitted, applies bundled migrations, and verifies the three tables, foreign keys, and vector dimension. Migration SQL is in `memorymesh/database/migrations/`; no extra migration tracking table is introduced.

## Use

```python
from memorymesh import ExtractionPipeline, SourceRecord
from memorymesh.extraction.embedding_generator import EmbeddingGenerator

pipeline = ExtractionPipeline(
    known_entities={"billing-service": ["billing"]},
    embedding_generator=EmbeddingGenerator(),
)
source = SourceRecord(event_date="2026-12-05")
result = pipeline.extract(
    "billing-service runs Python 3.12 in production and has 16 GB RAM.",
    source,
)

for item in result.facts:
    print(item.fact.model_dump())
print([item.model_dump() for item in result.review_items])
```

Step 2 retrieval is exposed through `memorymesh.retrieval.RetrievalPipeline`. It runs normalized subject, exact attribute, and vector searches; merges by `memory_id`; ranks all unique candidates with configurable weights; and preserves each candidate's `matched_by` sources. Every search applies the incoming fact's validity reference time (`valid_from <= reference_time` and `valid_until IS NULL OR valid_until > reference_time`). Each search currently has a 100-row database limit. The legacy `top_k` argument is accepted for compatibility but does not truncate results. The incoming Step 1 embedding is used for search only; retrieval does not persist it.

```python
from memorymesh.database.connection import PostgresConnection
from memorymesh.retrieval import RetrievalPipeline

database = PostgresConnection()
retriever = RetrievalPipeline(database)
top = retriever.retrieve(result.facts[0], top_k=10)
for candidate in top.candidates:
    print(candidate.memory.memory_id, candidate.matched_by, candidate.relevance_score)
```

Step 6 uses `PostgresMemoryRepository.store_accepted(source, accepted_fact, supersedes=...)` only after the Decision Engine accepts a confirmed fact. It stores the source, memory, and Step 1 vector in one transaction. For an accepted replacement, the Decision Engine supplies the memory IDs to close; their rows and vectors remain as history. Uncertain facts are stored as structured snapshots in `memory_reviews`, linked to their source, with `PENDING` status. They have no active-memory row or embedding and are excluded from retrieval, decisions, and execution. Type `reviews` in the CLI to inspect pending snapshots. Confirmation/resolution of a review is not yet implemented; a confirmed assertion must currently be submitted as a new fact.

## Module responsibilities

- `schemas/`: Pydantic source, fact, review, and result records.
- `nlp_processor.py`: spaCy model loading, sentence segmentation, and optional custom entity ruler patterns.
- `entity_extractor.py`: known entity aliases and conservative DevOps entity patterns.
- `attribute_extractor.py`: bounded first-pass rules for Python/Node versions, database, RAM, CPU, and environment.
- `context_extractor.py`: explicit environment, region, and project context.
- `temporal_extractor.py`: explicit validity-bound extraction relative to the episode's timezone-aware `SourceRecord.received_at` timestamp.
- `uncertainty_detector.py`: general linguistic uncertainty cues for the rule-based fallback.
- `normalizer.py`: canonical names for selected values.
- `validator.py`: evidence checks beyond Pydantic shape/type validation.
- `embedding_generator.py`: optional local embedding model.
- `pipeline.py`: wires components together; feature-specific changes should stay in their component.
- `retrieval/`: active-memory entity, attribute, and semantic search; deduplication and relevance ranking.
- `database/`: PostgreSQL connection, schema verification, migrations, retrieval queries, and accepted-fact writer.

## Important behavior and limits

The initial attribute vocabulary is deliberately small. Unknown attributes, missing entities, and unsupported values go to review instead of being guessed. One automatically created, timezone-aware `SourceRecord.received_at` timestamp is the episode reference and is copied to each extracted fact's `created_at`. Explicit start dates/times are preserved; otherwise confirmed present-tense facts use that reference time for `valid_from`. Uncertain facts retain an unknown `valid_from` when no explicit effective date is present. Explicit end dates/times populate `valid_until`; NULL means no known end date. `recorded_at` remains the database persistence timestamp. When a fact is superseded, its `expired_at` records when the replacement was stored while `valid_until` retains the earlier applicable real-world end. The CLI does not ask the user for an intake timestamp. Extraction labels uncertainty but does not establish whether a claim is true.

Retrieval's default relevance weights are entity `0.45`, attribute `0.25`, semantic similarity `0.20`, and context `0.10`; replace them through `RankingWeights` when evaluation data supports a better calibration. Context with no shared keys is treated as unknown. Source trust and age decay belong to the later decision engine, where they guide replacement without changing retrieval relevance or erasing history.

Custom known entities can be supplied to `ExtractionPipeline`. spaCy `EntityRuler` supports those names as NLP entities, while the entity extraction component resolves configured aliases to a canonical name. The first version uses transparent rules for the supported attribute vocabulary; extending coverage should add focused rules and examples to the relevant feature module.
