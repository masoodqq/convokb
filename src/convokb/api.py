"""REST API over the knowledge base (FastAPI).

    uvicorn convokb.api:app --reload        # CONVOKB_CONFIG=config/local.yaml
    GET  /health
    GET  /stats
    POST /search          {"query": "...", "k": 5, "filters": {"doc_type": "policy"}}
    POST /rag-prompt      same body -> prompt with citations to send to any LLM
    GET  /documents/{id}  full enriched document from the NoSQL store
    POST /ingest          trigger an incremental pipeline run
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import Settings
from .pipeline import Pipeline
from .search import KnowledgeBase, build_rag_prompt

app = FastAPI(title="ConvoKB - conversational knowledge base", version="1.0")
_state: dict = {}


def _kb() -> KnowledgeBase:
    if "kb" not in _state:
        p = Pipeline(Settings.load(os.environ.get("CONVOKB_CONFIG", "config/local.yaml")))
        _state["kb"] = KnowledgeBase(p)
    return _state["kb"]


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    filters: dict | None = None
    mode: str = "hybrid"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    kb = _kb()
    q = kb.p.wh.query
    return {
        "vectors": kb.p.vectors.count(),
        "documents_by_type": q("SELECT doc_type, count(*) n FROM kb_documents GROUP BY 1").to_dict("records"),
        "last_runs": q("SELECT run_id, status, started_at FROM pipeline_runs ORDER BY started_at DESC LIMIT 5")
        .to_dict("records"),
    }


@app.post("/search")
def search(req: SearchRequest):
    return {"query": req.query, "hits": _kb().search(req.query, req.k, req.filters, req.mode)}


@app.post("/rag-prompt")
def rag_prompt(req: SearchRequest):
    hits = _kb().search(req.query, req.k, req.filters, req.mode)
    return {"prompt": build_rag_prompt(req.query, hits), "citations": [h["chunk_id"] for h in hits]}


@app.get("/documents/{doc_id}")
def document(doc_id: str):
    d = _kb().p.docs.get("documents", doc_id)
    if not d:
        raise HTTPException(404, "document not found")
    return d


@app.post("/ingest")
def ingest():
    kb = _kb()
    st = kb.p.run()
    kb._bm25 = None  # refresh lexical index
    return st.as_dict()
