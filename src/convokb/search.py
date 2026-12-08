"""Knowledge-base retrieval: hybrid search = BM25 (lexical) + vector (semantic),
fused with Reciprocal Rank Fusion. Returns cited passages ready to hand to an
LLM for RAG answer generation."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .nlp import STOP


def _stem(t: str) -> str:
    """Tiny suffix stripper (charged/charges/charging -> charg). Swap for Snowball if needed."""
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class KnowledgeBase:
    def __init__(self, pipeline):
        self.p = pipeline
        self._bm25 = None

    def _lexical_index(self):
        if self._bm25 is None:
            df = self.p.wh.query("""SELECT c.chunk_id, c.doc_id, c.text, d.doc_type, d.title, d.source
                                    FROM kb_chunks c JOIN kb_documents d USING (doc_id)""")
            self._rows = df.to_dict("records")
            self._bm25 = BM25Okapi([_tokens(r["text"]) for r in self._rows]) if self._rows else None
        return self._bm25

    def search(self, query: str, k: int = 5, filters: dict | None = None, mode: str = "hybrid",
               rrf_k: int = 60, dedupe: bool = True) -> list[dict]:
        pool = max(k * 4, 20)
        ranked: dict[str, dict] = {}

        if mode in ("hybrid", "vector"):
            qv = self.p.embedder.embed([query])[0]
            for rank, hit in enumerate(self.p.vectors.search(qv, pool, filters)):
                e = ranked.setdefault(hit["id"], {"chunk_id": hit["id"], **_view(hit["payload"]), "rrf": 0.0})
                e["vector_score"] = round(hit["score"], 4)
                e["rrf"] += 1 / (rrf_k + rank + 1)

        if mode in ("hybrid", "lexical") and self._lexical_index():
            scores = self._bm25.get_scores(_tokens(query))
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            rank = 0
            for i in order:
                r = self._rows[i]
                if scores[i] <= 0 or rank >= pool:
                    break
                if filters and any(r.get(f) not in (v if isinstance(v, (list, tuple, set)) else [v])
                                   for f, v in filters.items() if f in r):
                    continue
                e = ranked.setdefault(r["chunk_id"], {"chunk_id": r["chunk_id"], **_view(r), "rrf": 0.0})
                e["bm25_score"] = round(float(scores[i]), 4)
                e["rrf"] += 1 / (rrf_k + rank + 1)
                rank += 1

        hits, seen = [], set()
        for e in sorted(ranked.values(), key=lambda e: -e["rrf"]):
            fp = re.sub(r"\W+", " ", e.get("text", "")).strip().lower()
            if dedupe and fp in seen:          # collapse identical passages (e.g. scripted agent lines)
                continue
            seen.add(fp)
            hits.append(e)
            if len(hits) == k:
                break
        for h in hits:
            h["rrf"] = round(h["rrf"], 5)
        return hits


def _view(p: dict) -> dict:
    return {k: p.get(k) for k in ("doc_id", "doc_type", "title", "source", "text") if k in p}


def build_rag_prompt(question: str, hits: list[dict]) -> str:
    """Context-stuffed prompt with numbered citations, for any LLM."""
    ctx = "\n\n".join(f"[{i + 1}] ({h['doc_type']}: {h['title']})\n{h['text']}" for i, h in enumerate(hits))
    return (f"Answer the question using only the sources below. Cite sources like [1].\n\n"
            f"{ctx}\n\nQuestion: {question}\nAnswer:")
