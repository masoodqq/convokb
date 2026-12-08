"""NoSQL document store for the enriched, nested knowledge-base documents
(full text, turns, entities, keyphrases, lineage) - the shape that doesn't fit
neatly in relational tables.

  * LocalDocStore - JSON-lines collections on disk (dev/CI)
  * MongoDocStore - MongoDB (docker-compose / Atlas / Cosmos DB Mongo API)
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path


class DocStore(ABC):
    @abstractmethod
    def upsert(self, collection: str, doc: dict, key: str = "_id") -> None: ...

    def upsert_many(self, collection: str, docs: list[dict], key: str = "_id") -> None:
        for d in docs:
            self.upsert(collection, d, key)

    @abstractmethod
    def get(self, collection: str, _id: str) -> dict | None: ...

    @abstractmethod
    def find(self, collection: str, query: dict | None = None, limit: int = 50) -> list[dict]: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...


class LocalDocStore(DocStore):
    def __init__(self, path: str):
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, dict]] = {}

    def _load(self, coll):
        if coll not in self._cache:
            f = self.dir / f"{coll}.jsonl"
            self._cache[coll] = {}
            if f.exists():
                for line in f.read_text().splitlines():
                    d = json.loads(line)
                    self._cache[coll][d["_id"]] = d
        return self._cache[coll]

    def _flush(self, coll):
        f = self.dir / f"{coll}.jsonl"
        tmp = f.with_suffix(".tmp")
        tmp.write_text("\n".join(json.dumps(d, default=str) for d in self._cache[coll].values()) + "\n")
        tmp.replace(f)

    def upsert(self, collection, doc, key="_id"):
        self._load(collection)[doc[key]] = doc
        self._flush(collection)

    def upsert_many(self, collection, docs, key="_id"):
        store = self._load(collection)
        for d in docs:
            store[d[key]] = d
        if docs:
            self._flush(collection)

    def get(self, collection, _id):
        return self._load(collection).get(_id)

    def find(self, collection, query=None, limit=50):
        out = []
        for d in self._load(collection).values():
            if all(_dotget(d, k) == v for k, v in (query or {}).items()):
                out.append(d)
                if len(out) >= limit:
                    break
        return out

    def count(self, collection):
        return len(self._load(collection))


def _dotget(d, path):
    for p in path.split("."):
        d = d.get(p) if isinstance(d, dict) else None
    return d


class MongoDocStore(DocStore):
    def __init__(self, url: str, database: str = "convokb"):
        from pymongo import MongoClient

        self.db = MongoClient(url)[database]

    def upsert(self, collection, doc, key="_id"):
        self.db[collection].replace_one({key: doc[key]}, doc, upsert=True)

    def get(self, collection, _id):
        return self.db[collection].find_one({"_id": _id})

    def find(self, collection, query=None, limit=50):
        return list(self.db[collection].find(query or {}).limit(limit))

    def count(self, collection):
        return self.db[collection].count_documents({})


def build_docstore(cfg: dict) -> DocStore:
    cfg = dict(cfg)
    kind = cfg.pop("backend", "local")
    return {"local": LocalDocStore, "mongodb": MongoDocStore}[kind](**cfg)
