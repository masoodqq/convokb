-- Warehouse schema (portable: SQLite for local dev, PostgreSQL in docker/cloud).
-- Operational tables track lineage + idempotency; dims/facts serve analytics;
-- kb_* tables are the relational side of the knowledge base.

-- ------------------------------------------------------------ operations ---
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id       TEXT PRIMARY KEY,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT,
    stats_json   TEXT
);

CREATE TABLE IF NOT EXISTS ingestion_log (            -- one row per raw object landed
    sha256       TEXT PRIMARY KEY,                     -- content hash => exactly-once processing
    source       TEXT NOT NULL,
    source_uri   TEXT NOT NULL,
    lake_key     TEXT NOT NULL,
    status       TEXT NOT NULL,                        -- processed | dead_letter
    error        TEXT,
    run_id       TEXT,
    ingested_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS source_watermarks (        -- incremental extraction state
    source       TEXT PRIMARY KEY,
    watermark    TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

-- ------------------------------------------------------------ dimensions ---
CREATE TABLE IF NOT EXISTS dim_customer (
    customer_id TEXT PRIMARY KEY, first_name TEXT, last_name TEXT, email_hash TEXT, city TEXT,
    plan_id TEXT, tenure_months INTEGER, lifetime_value REAL, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS dim_agent (
    agent_id TEXT PRIMARY KEY, name TEXT, team TEXT, hire_date TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS dim_plan (
    plan_id TEXT PRIMARY KEY, name TEXT, monthly_price REAL, data_gb REAL, roaming BOOLEAN
);
CREATE TABLE IF NOT EXISTS fact_ticket (
    ticket_id TEXT PRIMARY KEY, customer_id TEXT, category TEXT, status TEXT, priority TEXT,
    created_at TEXT, updated_at TEXT
);

-- ----------------------------------------------------------------- facts ---
CREATE TABLE IF NOT EXISTS fact_call (
    call_id            TEXT PRIMARY KEY,
    doc_id             TEXT,
    customer_id        TEXT,
    agent_id           TEXT,
    started_at         TEXT,
    channel            TEXT,
    duration_sec       REAL,
    n_turns            INTEGER,
    intent             TEXT,
    intent_confidence  REAL,
    customer_sentiment REAL,
    sentiment_label    TEXT,
    sentiment_shift    REAL,          -- last customer turn minus first: did the agent turn it around?
    resolved           BOOLEAN,
    pii_redactions     INTEGER
);
CREATE TABLE IF NOT EXISTS fact_utterance (
    utterance_id TEXT PRIMARY KEY, call_id TEXT, turn_index INTEGER, speaker TEXT,
    start_sec REAL, end_sec REAL, sentiment REAL, text TEXT
);

-- --------------------------------------------------------- knowledge base ---
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id TEXT PRIMARY KEY, source TEXT, doc_type TEXT, title TEXT, source_uri TEXT, lake_key TEXT,
    n_chunks INTEGER, n_chars INTEGER, pii_redactions INTEGER, keyphrases TEXT, entities TEXT,
    content_sha256 TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS kb_chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT, chunk_index INTEGER, n_tokens INTEGER, text TEXT
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON kb_chunks (doc_id);
CREATE INDEX IF NOT EXISTS ix_call_agent ON fact_call (agent_id);
CREATE INDEX IF NOT EXISTS ix_utt_call ON fact_utterance (call_id);
