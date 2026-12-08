"""Pipeline orchestrator: Extract -> Land (bronze) -> Parse (silver) -> Enrich/Chunk/Embed (gold) -> Load.

Medallion layout in the data lake (local folder, S3 or Azure Blob):

    bronze/source=<name>/ingest_date=<YYYY-MM-DD>/<sha256><ext>   immutable raw bytes, content-addressed
    dead_letter/source=<name>/<sha256>.error.json                   unparseable inputs + error, for replay
    silver/documents/run_id=<id>/part-0.parquet                     clean, PII-redacted text + metadata
    silver/utterances/run_id=<id>/part-0.parquet                    one row per transcript turn
    gold/chunks/run_id=<id>/part-0.parquet                          retrieval units fed to the vector DB
    gold/fact_call/run_id=<id>/part-0.parquet                       call-level analytics features
    _quality/run_id=<id>.json                                       data-quality report

Guarantees:
  * Idempotent: raw objects are keyed by SHA-256; re-runs skip already-processed content.
  * Incremental: per-source watermarks (mtime / updated_at) limit what connectors pull.
  * Updates: a changed document (same doc_id, new content) replaces its chunks + vectors.
  * Fault tolerant: one bad file goes to dead_letter, the run continues.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from . import nlp
from .config import Settings
from .connectors import build_connector
from .docstore import build_docstore
from .embeddings import build_embedder
from .parsers import Document, ParseError, Table, parse, stable_id
from .quality import run_checks
from .storage import build_object_store
from .vectorstore import build_vectorstore
from .warehouse import Warehouse

log = logging.getLogger("convokb")

# Structured-source mapping: source table -> (warehouse table, primary key, transform)
TABLE_MAP = {
    "customers": ("dim_customer", "customer_id",
                  lambda df: df.assign(email_hash=df["email"].map(
                      lambda e: hashlib.sha256(str(e).lower().encode()).hexdigest()))
                  .drop(columns=["email", "phone"])),          # PII minimization: hash email, drop phone
    "agents": ("dim_agent", "agent_id", lambda df: df),
    "tickets": ("fact_ticket", "ticket_id", lambda df: df),
}


@dataclass
class RunStats:
    run_id: str
    extracted: int = 0
    skipped_duplicates: int = 0
    dead_letters: int = 0
    documents: int = 0
    chunks: int = 0
    vectors: int = 0
    table_rows: Counter = field(default_factory=Counter)
    pii_redactions: Counter = field(default_factory=Counter)
    by_source: Counter = field(default_factory=Counter)
    seconds: float = 0.0
    quality_failed: int = 0

    def as_dict(self):
        d = self.__dict__.copy()
        for k in ("table_rows", "pii_redactions", "by_source"):
            d[k] = dict(d[k])
        return d


class Pipeline:
    def __init__(self, settings: Settings):
        self.s = settings
        self.lake = build_object_store(settings.lake)
        self.wh = Warehouse(settings.warehouse_url)
        self.docs = build_docstore(settings.docstore)
        self.embedder = build_embedder(settings.embedder)
        self.vectors = build_vectorstore(settings.vectorstore, self.embedder.dim)

    # ================================================================ run ===
    def run(self, only: list[str] | None = None, full_refresh: bool = False) -> RunStats:
        t0 = time.time()
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
        st = RunStats(run_id)
        self.wh.start_run(run_id)
        try:
            documents = self._extract_and_land(st, only, full_refresh)
            frames = self._transform_and_load(documents, st)
            self._quality(frames, st)
            st.seconds = round(time.time() - t0, 2)
            self.wh.finish_run(run_id, "failed_quality" if st.quality_failed else "success", st.as_dict())
        except Exception:
            self.wh.finish_run(run_id, "error", st.as_dict())
            raise
        return st

    # ================================================== extract + bronze ===
    def _extract_and_land(self, st: RunStats, only, full_refresh) -> list[Document]:
        documents: list[Document] = []
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        for src in self.s.sources:
            name = src["name"]
            if only and name not in only:
                continue
            conn = build_connector(src)
            since = None if full_refresh else self.wh.get_watermark(name)
            high = since
            log.info("extract source=%s since=%s", name, since)
            for rec in conn.extract(since):
                st.extracted += 1
                high = max(high or rec.watermark, rec.watermark)
                sha = rec.sha256
                if not full_refresh and self.wh.seen(sha):
                    st.skipped_duplicates += 1
                    continue
                key = f"bronze/source={name}/ingest_date={today}/{sha}{rec.extension}"
                if not self.lake.exists(key):
                    self.lake.put(key, rec.data, rec.content_type)
                try:
                    parsed = parse(rec)
                except ParseError as e:
                    st.dead_letters += 1
                    self.lake.put(f"dead_letter/source={name}/{sha}.error.json", json.dumps({
                        "source_uri": rec.source_uri, "bronze_key": key, "error": str(e),
                        "run_id": st.run_id}).encode(), "application/json")
                    self.wh.log_ingestion(sha256=sha, source=name, source_uri=rec.source_uri, lake_key=key,
                                          status="dead_letter", error=str(e), run_id=st.run_id)
                    log.warning("dead-letter %s: %s", rec.source_uri, e)
                    continue
                if isinstance(parsed, Table):
                    self._load_table(parsed, st)
                else:
                    for d in parsed:
                        d.metadata["bronze_key"] = key
                    documents.extend(parsed)
                st.by_source[name] += 1
                self.wh.log_ingestion(sha256=sha, source=name, source_uri=rec.source_uri, lake_key=key,
                                      status="processed", error=None, run_id=st.run_id)
            if high:
                self.wh.set_watermark(name, high)
        return documents

    def _load_table(self, t: Table, st: RunStats):
        if t.name not in TABLE_MAP:
            log.warning("no mapping for table %s - landed in bronze only", t.name)
            return
        target, pk, fn = TABLE_MAP[t.name]
        st.table_rows[target] += self.wh.upsert_df(target, fn(t.df.copy()), pk)

    # ====================================== silver + gold + serving load ===
    def _transform_and_load(self, documents: list[Document], st: RunStats) -> dict[str, pd.DataFrame]:
        plan_docs = [d for d in documents if d.doc_type == "catalog_record"]
        if plan_docs:
            rows = [d.metadata["record"] for d in plan_docs]
            st.table_rows["dim_plan"] += self.wh.upsert("dim_plan", rows, "plan_id")
        gazetteer = {"PRODUCT": self.wh.query("SELECT name FROM dim_plan")["name"].tolist(),
                     "ORG": ["Acme Mobile"]}

        doc_rows, chunk_rows, utt_rows, call_rows, nosql = [], [], [], [], []
        cfg = self.s.chunking
        for d in documents:
            # ---- PII redaction happens BEFORE anything leaves bronze ----
            d.text, pii = nlp.redact_pii(d.text)
            if d.turns:
                for t in d.turns:
                    t["text"], _ = nlp.redact_pii(t["text"])
            st.pii_redactions.update(pii)
            n_pii = sum(pii.values())

            ents = nlp.extract_entities(d.text, gazetteer)
            kps = nlp.keyphrases(d.text)
            if d.doc_type == "transcript":
                chunks = nlp.chunk_transcript(d.turns, cfg["max_tokens"], cfg.get("overlap_turns", 1))
                call_rows.append(self._call_features(d, n_pii))
                for t in d.turns:
                    utt_rows.append({"utterance_id": f"{d.metadata['call_id']}-{t['turn_index']}",
                                     "call_id": d.metadata["call_id"], **t, "sentiment": nlp.sentiment(t["text"])})
            else:
                chunks = nlp.chunk_text(d.text, cfg["max_tokens"], cfg["overlap"])

            content_sha = hashlib.sha256(d.text.encode()).hexdigest()
            base_payload = {"doc_id": d.doc_id, "doc_type": d.doc_type, "source": d.source, "title": d.title}
            if d.doc_type == "transcript":
                base_payload.update(intent=call_rows[-1]["intent"], agent_id=d.metadata.get("agent_id"),
                                    call_id=d.metadata["call_id"])
            for c in chunks:
                chunk_rows.append({"chunk_id": stable_id(d.doc_id, str(c.index), content_sha), "doc_id": d.doc_id,
                                   "chunk_index": c.index, "n_tokens": c.n_tokens, "text": c.text,
                                   "payload": {**base_payload, **c.meta, "chunk_index": c.index}})
            doc_rows.append({"doc_id": d.doc_id, "source": d.source, "doc_type": d.doc_type, "title": d.title,
                             "source_uri": d.source_uri, "lake_key": d.metadata.get("bronze_key"),
                             "n_chunks": len(chunks), "n_chars": len(d.text), "pii_redactions": n_pii,
                             "keyphrases": json.dumps(kps), "entities": json.dumps(ents),
                             "content_sha256": content_sha, "updated_at": datetime.now(timezone.utc).isoformat()})
            nosql.append({"_id": d.doc_id, "doc_type": d.doc_type, "source": d.source, "title": d.title,
                          "text": d.text, "turns": d.turns, "entities": ents, "keyphrases": kps,
                          "metadata": {k: v for k, v in d.metadata.items() if k != "record"},
                          "lineage": {"source_uri": d.source_uri, "bronze_key": d.metadata.get("bronze_key"),
                                      "run_id": st.run_id, "embedder": self.embedder.name}})

        docs_df, chunks_df = pd.DataFrame(doc_rows), pd.DataFrame(chunk_rows)
        utt_df, calls_df = pd.DataFrame(utt_rows), pd.DataFrame(call_rows)

        # ---- lake: silver + gold parquet ----
        self._write_parquet(f"silver/documents/run_id={st.run_id}/part-0.parquet", docs_df)
        self._write_parquet(f"silver/utterances/run_id={st.run_id}/part-0.parquet", utt_df)
        self._write_parquet(f"gold/chunks/run_id={st.run_id}/part-0.parquet",
                            chunks_df.drop(columns=["payload"], errors="ignore"))
        self._write_parquet(f"gold/fact_call/run_id={st.run_id}/part-0.parquet", calls_df)

        # ---- serving stores ----
        if not chunks_df.empty:
            for doc_id in docs_df["doc_id"]:            # replace-on-update semantics
                self.vectors.delete_by_doc(doc_id)
                self.wh.delete_where("kb_chunks", "doc_id", doc_id)
            batch = 128
            for s in range(0, len(chunks_df), batch):
                part = chunks_df.iloc[s:s + batch]
                vecs = self.embedder.embed(part["text"].tolist())
                self.vectors.upsert(part["chunk_id"].tolist(), vecs,
                                    [{**p, "text": t} for p, t in zip(part["payload"], part["text"], strict=True)])
                st.vectors += len(part)
            self.wh.upsert_df("kb_chunks", chunks_df.drop(columns=["payload"]), "chunk_id")
        for table, df, pk in (("kb_documents", docs_df, "doc_id"), ("fact_call", calls_df, "call_id"),
                              ("fact_utterance", utt_df, "utterance_id")):
            if not df.empty:
                self.wh.upsert_df(table, df, pk)
        self.docs.upsert_many("documents", nosql)

        st.documents, st.chunks = len(docs_df), len(chunks_df)
        return {"documents": docs_df, "chunks": chunks_df, "calls": calls_df}

    @staticmethod
    def _call_features(d: Document, n_pii: int) -> dict:
        cust = [t for t in d.turns if t["speaker"] == "customer"]
        cust_text = " ".join(t["text"] for t in cust)
        intent, conf = nlp.classify_intent(d.text)
        s = nlp.sentiment(cust_text)
        shift = nlp.sentiment(cust[-1]["text"]) - nlp.sentiment(cust[0]["text"]) if cust else 0.0
        m = d.metadata
        return {"call_id": m["call_id"], "doc_id": d.doc_id, "customer_id": m.get("customer_id"),
                "agent_id": m.get("agent_id"), "started_at": m.get("started_at"), "channel": m.get("channel"),
                "duration_sec": m.get("duration_sec"), "n_turns": len(d.turns), "intent": intent,
                "intent_confidence": conf, "customer_sentiment": round(s, 3),
                "sentiment_label": nlp.sentiment_label(s), "sentiment_shift": round(shift, 3),
                "resolved": bool(m.get("resolved")), "pii_redactions": n_pii}

    def _write_parquet(self, key: str, df: pd.DataFrame):
        if df.empty:
            return
        buf = io.BytesIO()
        out = df.copy()
        for c in out.columns:  # nested python objects -> JSON strings for portable parquet
            if out[c].map(lambda v: isinstance(v, (dict, list))).any():
                out[c] = out[c].map(json.dumps)
        out.to_parquet(buf, index=False, compression="zstd")
        self.lake.put(key, buf.getvalue(), "application/vnd.apache.parquet")

    def _quality(self, frames, st: RunStats):
        results = run_checks(frames["documents"], frames["chunks"], frames["calls"])
        st.quality_failed = sum(1 for r in results if r["critical"] and not r["passed"])
        self.lake.put(f"_quality/run_id={st.run_id}.json", json.dumps(results, indent=2, default=str).encode(),
                      "application/json")
        for r in results:
            (log.info if r["passed"] else log.error)("quality %-32s %s", r["check"], "PASS" if r["passed"] else "FAIL")
