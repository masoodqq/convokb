"""Vector database layer.

`VectorStore` interface with three implementations:
  * LocalVectorStore - numpy + parquet on disk, exact cosine search (dev/CI)
  * QdrantStore      - Qdrant (HNSW index, payload filtering)
  * PgVectorStore    - Postgres + pgvector (HNSW index, SQL filtering)

All support idempotent upserts keyed by chunk_id and metadata filters, so
re-running ingestion never creates duplicate vectors.
"""
from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, ids: list[str], vectors: np.ndarray, payloads: list[dict]) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int = 5, filters: dict | None = None) -> list[dict]: ...

    @abstractmethod
    def delete_by_doc(self, doc_id: str) -> None: ...

    @abstractmethod
    def count(self) -> int: ...


def _match(payload: dict, filters: dict | None) -> bool:
    if not filters:
        return True
    for k, v in filters.items():
        pv = payload.get(k)
        if isinstance(v, (list, tuple, set)):
            if pv not in v:
                return False
        elif pv != v:
            return False
    return True


class LocalVectorStore(VectorStore):
    def __init__(self, path: str, dim: int):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._vec_path, self._meta_path = self.dir / "vectors.npy", self.dir / "payloads.parquet"
        if self._vec_path.exists():
            self.vectors = np.load(self._vec_path)
            meta = pd.read_parquet(self._meta_path)
            self.ids = meta["id"].tolist()
            self.payloads = [json.loads(p) for p in meta["payload"]]
        else:
            self.vectors, self.ids, self.payloads = np.zeros((0, dim), np.float32), [], []

    def _save(self):
        np.save(self._vec_path, self.vectors)
        pd.DataFrame({"id": self.ids, "payload": [json.dumps(p) for p in self.payloads]}).to_parquet(self._meta_path)

    def upsert(self, ids, vectors, payloads):
        pos = {i: n for n, i in enumerate(self.ids)}
        new_v, new_ids, new_p = [], [], []
        for i, v, p in zip(ids, vectors, payloads, strict=True):
            if i in pos:
                self.vectors[pos[i]], self.payloads[pos[i]] = v, p
            else:
                new_v.append(v)
                new_ids.append(i)
                new_p.append(p)
        if new_v:
            self.vectors = np.vstack([self.vectors, np.asarray(new_v, np.float32)])
            self.ids += new_ids
            self.payloads += new_p
        self._save()

    def search(self, vector, k=5, filters=None):
        if not self.ids:
            return []
        scores = self.vectors @ vector.astype(np.float32)
        order = np.argsort(-scores)
        out = []
        for n in order:
            if _match(self.payloads[n], filters):
                out.append({"id": self.ids[n], "score": float(scores[n]), "payload": self.payloads[n]})
                if len(out) == k:
                    break
        return out

    def delete_by_doc(self, doc_id):
        keep = [n for n, p in enumerate(self.payloads) if p.get("doc_id") != doc_id]
        self.vectors = self.vectors[keep]
        self.ids = [self.ids[n] for n in keep]
        self.payloads = [self.payloads[n] for n in keep]
        self._save()

    def count(self):
        return len(self.ids)


class QdrantStore(VectorStore):
    def __init__(self, url: str, collection: str, dim: int, api_key: str | None = None):
        from qdrant_client import QdrantClient, models

        self.m, self.collection = models, collection
        self.client = (QdrantClient(location=":memory:") if url == ":memory:"
                       else QdrantClient(url=url, api_key=api_key or None))
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE))
            for field in ("doc_id", "doc_type", "source", "intent"):
                self.client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _uuid(i: str) -> str:  # Qdrant ids must be ints or UUIDs
        return str(uuid.uuid5(uuid.NAMESPACE_URL, i))

    def upsert(self, ids, vectors, payloads):
        pts = [self.m.PointStruct(id=self._uuid(i), vector=v.tolist(), payload={**p, "chunk_id": i})
               for i, v, p in zip(ids, vectors, payloads, strict=True)]
        for s in range(0, len(pts), 256):
            self.client.upsert(self.collection, pts[s:s + 256])

    def _filter(self, filters):
        if not filters:
            return None
        conds = [self.m.FieldCondition(key=k, match=self.m.MatchAny(any=list(v)) if isinstance(v, (list, tuple, set))
                                       else self.m.MatchValue(value=v)) for k, v in filters.items()]
        return self.m.Filter(must=conds)

    def search(self, vector, k=5, filters=None):
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k,
                                       query_filter=self._filter(filters)).points
        return [{"id": r.payload["chunk_id"], "score": r.score, "payload": r.payload} for r in res]

    def delete_by_doc(self, doc_id):
        self.client.delete(self.collection, points_selector=self._filter({"doc_id": doc_id}))

    def count(self):
        return self.client.count(self.collection).count


class PgVectorStore(VectorStore):
    def __init__(self, url: str, dim: int, table: str = "kb_vectors"):
        from sqlalchemy import create_engine, text

        self.engine, self.table, self.text = create_engine(url), table, text
        with self.engine.begin() as c:
            c.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            c.execute(text(f"""CREATE TABLE IF NOT EXISTS {table} (
                chunk_id TEXT PRIMARY KEY, doc_id TEXT, embedding vector({dim}), payload JSONB)"""))
            c.execute(text(f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
                           f"USING hnsw (embedding vector_cosine_ops)"))
            c.execute(text(f"CREATE INDEX IF NOT EXISTS {table}_payload ON {table} USING gin (payload)"))

    @staticmethod
    def _lit(v) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in v) + "]"

    def upsert(self, ids, vectors, payloads):
        rows = [{"i": i, "d": p.get("doc_id"), "e": self._lit(v), "p": json.dumps(p)}
                for i, v, p in zip(ids, vectors, payloads, strict=True)]
        with self.engine.begin() as c:
            c.execute(self.text(f"""INSERT INTO {self.table} VALUES (:i, :d, CAST(:e AS vector), CAST(:p AS jsonb))
                ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding, payload = EXCLUDED.payload"""),
                rows)

    def search(self, vector, k=5, filters=None):
        where = " WHERE payload @> CAST(:f AS jsonb)" if filters else ""
        sql = (f"SELECT chunk_id, 1 - (embedding <=> CAST(:q AS vector)) AS score, payload FROM {self.table}"
               f"{where} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k")
        params = {"q": self._lit(vector), "k": k}
        if filters:  # JSONB containment covers exact-match filters
            params["f"] = json.dumps({k_: v for k_, v in filters.items() if not isinstance(v, (list, set, tuple))})
        with self.engine.connect() as c:
            return [{"id": r[0], "score": float(r[1]), "payload": r[2]} for r in c.execute(self.text(sql), params)]

    def delete_by_doc(self, doc_id):
        with self.engine.begin() as c:
            c.execute(self.text(f"DELETE FROM {self.table} WHERE doc_id = :d"), {"d": doc_id})

    def count(self):
        with self.engine.connect() as c:
            return c.execute(self.text(f"SELECT count(*) FROM {self.table}")).scalar()


def build_vectorstore(cfg: dict, dim: int) -> VectorStore:
    cfg = dict(cfg)
    kind = cfg.pop("backend", "local")
    return {"local": LocalVectorStore, "qdrant": QdrantStore, "pgvector": PgVectorStore}[kind](dim=dim, **cfg)
