# ConvoKB: Conversational Knowledge-Base Ingestion Platform

A complete data-engineering pipeline that turns messy enterprise data into a searchable knowledge base. The data includes **structured** CRM tables, **semi-structured** API payloads and call transcripts, and **unstructured** PDFs, Word documents, HTML and Markdown. The knowledge base is built for conversational AI and RAG (retrieval-augmented generation).

It ingests from databases, folders and REST APIs and lands raw data in an **S3 or Azure Blob data lake** with a bronze/silver/gold layout. It parses and **redacts PII** from documents and transcripts, and enriches them with **NLP** (entities, key phrases, sentiment, intent). It then chunks and embeds the text and loads it into a **vector database**, a **SQL warehouse** and a **NoSQL document store**. Search is **hybrid (BM25 plus vector)** and served through a REST API. A **Go** edge agent handles high-throughput file landing.

The whole thing runs on a laptop with no external services (`make demo`). Switching to AWS, Azure or docker-compose is a config change, not a code change.

---

## Description

| Area | Implementation |
|---|---|
| Structured/unstructured data engineering & ingestion | `connectors.py` (SQL, filesystem, REST) + `parsers.py` (PDF, DOCX, HTML, MD, JSON transcripts, Parquet) |
| Data connectivity | Pluggable connectors with incremental **watermarks**, pagination, retries, bearer auth |
| Data ingestion | Content-addressed (SHA-256) **idempotent** landing, dead-letter queue, lineage log, Go agent with worker pool |
| Data engineering, ETL/ELT | Medallion lake (bronze → silver → gold), ELT analytics in **DuckDB** on Parquet, SCD-1 upserts into star schema |
| Knowledge base creation | Conversation-aware chunking → embeddings → vector DB + `kb_documents`/`kb_chunks` + enriched docs in NoSQL, hybrid retrieval + RAG prompt API |
| SQL | `src/convokb/schema.sql` (star schema + ops tables), `sql/analytics.sql`, SQLAlchemy upserts portable across SQLite/Postgres |
| NoSQL | `docstore.py`: MongoDB (also Cosmos DB Mongo API) for nested enriched docs; local JSONL fallback |
| Python / Golang | Python pipeline + API; `go/lake-agent` concurrent ingestion agent with tests |
| Databases, data lakes | Postgres, SQLite, MongoDB, Parquet lake with Hive partitions, DuckDB |
| Vector databases | `vectorstore.py`: **Qdrant**, **pgvector** (HNSW), local numpy, with idempotent upserts, metadata filters, delete-by-doc |
| AWS S3 / Azure Blob | `storage.py`: `S3ObjectStore` (AWS or MinIO), `AzureBlobStore` (Blob/ADLS Gen2), `LocalObjectStore` |
| NLP / document processing | `nlp.py`: PII redaction, NER (spaCy if installed), RAKE key phrases, sentiment with negation, intent, token-budget chunking |

---

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    A[(CRM DB<br/>SQL)]
    B[REST APIs<br/>JSON]
    C[Call transcripts<br/>JSON + PII]
    D[PDF / DOCX / HTML / MD]
  end

  G[Go lake-agent<br/>worker pool] -->|content-addressed| BR
  A & B & C & D --> CN[Connectors<br/>incremental watermarks]
  CN --> BR[(Bronze<br/>raw bytes, SHA-256)]
  BR --> P[Parsers<br/>doc processing]
  P -- unparseable --> DL[(Dead letter)]
  P --> NLP[PII redaction · NER ·<br/>key phrases · sentiment · intent]
  NLP --> SV[(Silver<br/>Parquet)]
  NLP --> CH[Chunking + Embeddings]
  CH --> GD[(Gold<br/>Parquet)]
  CH --> VDB[(Vector DB<br/>Qdrant / pgvector)]
  NLP --> SQL[(SQL warehouse<br/>star schema)]
  NLP --> NOSQL[(NoSQL<br/>MongoDB)]
  P -- tables --> SQL
  VDB & SQL --> API[Hybrid search + RAG API<br/>FastAPI]
  SV & GD --> DUCK[DuckDB ELT analytics]
  NLP --> QC[Data-quality checks]
```

**Lake layout** (identical on local disk, S3 and Azure Blob):

```
bronze/source=<name>/ingest_date=YYYY-MM-DD/<sha256>.<ext>   immutable raw, replayable
dead_letter/source=<name>/<sha256>.error.json                  failures + reason
silver/documents|utterances/run_id=<id>/part-0.parquet         clean, PII-redacted
gold/chunks|fact_call/run_id=<id>/part-0.parquet               model/analytics-ready
_quality/run_id=<id>.json                                      data-quality report
_manifests/lake-agent.jsonl                                    Go agent lineage
```

---

## Quickstart

```bash
pip install -e ".[dev]"          # Python 3.10+
make demo                        # generate data → ingest → analytics → search
make test                        # 21 tests: unit, e2e, and S3/Mongo/Qdrant backends via fakes
make go-test && make go-run      # Go agent (Go 1.22+)
make api                         # http://localhost:8000/docs
```

Full stack with MinIO, Postgres+pgvector, MongoDB and Qdrant:

```bash
pip install -e ".[cloud]"
docker compose up -d
make ingest CONFIG=config/docker.yaml
```

### What a run looks like

```text
$ make ingest
WARNING dead-letter .../CALL-CORRUPT.json: JSONDecodeError ...      ← bad file quarantined, run continues
INFO quality chunks.no_pii_leakage            PASS
INFO quality chunks.referential_integrity     PASS
{ "extracted": 43, "dead_letters": 1, "documents": 42, "chunks": 76, "vectors": 76,
  "table_rows": {"dim_customer": 40, "dim_agent": 8, "fact_ticket": 70, "dim_plan": 4},
  "pii_redactions": {"EMAIL": 6, "PHONE": 6, "CARD": 3}, "quality_failed": 0 }

$ make ingest        # second run: incremental, so nothing new to do
{ "extracted": 0, "documents": 0, ... }

$ python -m convokb.cli search "customer was charged twice and wants a refund" --type transcript
[1] transcript  Call CALL-20010   rrf=0.0325 vec=0.234 bm25=6.46
    CUSTOMER: Hi, I was charged twice on my last bill and I'm really frustrated.
    AGENT: I'm sorry about that, let me look into your billing history.
[2] transcript  Call CALL-20008   ...
    CUSTOMER: My account email is [EMAIL] and my number is [PHONE].     ← redacted before indexing

$ python -m convokb.cli analytics intent_summary          # DuckDB directly on Parquet
         intent  calls  avg_duration_sec  avg_sentiment  avg_sentiment_shift  resolution_rate
   plan_upgrade      8              44.5           1.00                 0.75              1.0
   cancellation      6              52.3          -1.00                 1.00              0.0
```

---

## Design decisions (talking points)

**Idempotency and exactly-once.** Every raw object is keyed by its SHA-256 hash, both in the lake path and in `ingestion_log`. Re-running the pipeline, or two agents landing the same file, can never create duplicates. Chunk IDs come from `(doc_id, chunk_index, content_hash)`, and vector upserts are keyed by chunk ID.

**Incremental by default.** Each source keeps a watermark (`updated_at` for SQL, mtime for files, `updated_since` for APIs) in `source_watermarks`. `--full-refresh` reprocesses everything from bronze.

**Updates, not just inserts.** When a document changes (same `doc_id`, new content), its old chunks and vectors are deleted before the new ones are written. The vector DB and SQL never hold stale chunks, and a test covers this.

**Failures are data.** A corrupt file goes to `dead_letter/` with the error and the bronze key for replay. It does not stop the run.

**PII is handled at the boundary.** Transcripts are redacted *before* silver, so nothing downstream (lake, vectors, SQL, NoSQL) sees raw emails, phones or card numbers. CRM emails are hashed for joins and phones are dropped. A data-quality check scans every chunk for leaks and fails the run if it finds one.

**The right store for each access pattern.**
- **Parquet lake:** cheap, replayable history, and ELT with DuckDB or Athena.
- **SQL:** joins, BI and governance metrics.
- **NoSQL:** nested enriched documents with lineage.
- **Vector DB:** semantic retrieval.

**Hybrid retrieval.** BM25 catches exact terms (plan names, "ETF", error codes). Vectors catch paraphrases. Reciprocal Rank Fusion combines the two without score calibration, and near-duplicate passages (scripted agent lines) are collapsed.

**Conversation-aware chunking.** Transcripts are chunked on speaker-turn boundaries, never mid-utterance, with one turn of overlap. Each chunk keeps its start and end timestamps so an answer can cite the exact moment in a call.

**Offline-first embeddings.** The default `HashingEmbedder` (hashing plus a fixed random projection) is stateless and deterministic, so CI needs no model download and incremental indexing needs no refit. For real semantic quality, switch to `sentence-transformers` in config.

**Cloud-agnostic.** `ObjectStore`, `VectorStore`, `DocStore` and `Connector` are interfaces. `config/local.yaml`, `docker.yaml` and `azure.yaml` show the same code running on a laptop, AWS-style infrastructure, or Azure.

**Why Go for the agent.** Landing files is I/O-bound and runs close to the source systems. A single static binary with a goroutine worker pool, atomic writes and a crash-safe manifest is easy to deploy next to a contact-center export share. It writes the same bronze layout the Python pipeline reads.

---

## Project layout

```
src/convokb/
  connectors.py    SQL / filesystem / REST connectors with watermarks
  storage.py       Local / S3 / Azure Blob object stores
  parsers.py       PDF, DOCX, HTML, MD, transcript JSON, API JSON, Parquet → Document | Table
  nlp.py           PII redaction, NER, RAKE, sentiment, intent, chunking
  embeddings.py    Hashing (offline) and sentence-transformers embedders
  vectorstore.py   Local, Qdrant, pgvector
  docstore.py      Local JSONL, MongoDB
  warehouse.py     SQLAlchemy warehouse: upserts, lineage, watermarks
  pipeline.py      Orchestrator (bronze → silver → gold → serving)
  quality.py       Data-quality checks
  search.py        Hybrid BM25 + vector search, RAG prompt builder
  analytics.py     DuckDB queries on the lake
  api.py / cli.py  FastAPI service and CLI
go/lake-agent/     Concurrent Go ingestion agent + tests
sql/               analytics.sql (schema.sql ships inside the package)
scripts/           synthetic multi-format data generator
tests/             unit, end-to-end, cloud-backend tests (moto, mongomock, in-memory Qdrant)
```

## Possible extensions

- Orchestrate with Airflow or Dagster (each stage is already a separate method).
- OCR (Tesseract or Textract) for scanned PDFs. These currently land in dead-letter with a clear reason.
- Speech-to-text front end (Whisper) so raw call audio becomes transcripts.
- CDC from Postgres with Debezium and Kafka in place of watermark polling.
- LLM answer generation on `/rag-prompt` output, plus retrieval evaluation (recall@k on a labeled query set).

All data in this repo is synthetic. The company and people are fictional.
