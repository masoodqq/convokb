"""Lightweight data-quality checks (Great-Expectations style, zero dependencies).

Each check returns a result dict; `critical` failures mark the run as failed so
bad data never silently reaches the knowledge base."""
from __future__ import annotations

import pandas as pd

from .nlp import PII_PATTERNS


def _r(name, passed, critical=True, **detail):
    return {"check": name, "passed": bool(passed), "critical": critical, **detail}


def run_checks(documents: pd.DataFrame, chunks: pd.DataFrame, calls: pd.DataFrame) -> list[dict]:
    res = []
    if not documents.empty:
        res.append(_r("documents.doc_id_unique", documents["doc_id"].is_unique))
        res.append(_r("documents.text_not_empty", (documents["n_chars"] > 0).all()))
    if not chunks.empty:
        res.append(_r("chunks.chunk_id_unique", chunks["chunk_id"].is_unique))
        res.append(_r("chunks.token_budget", (chunks["n_tokens"] <= 400).all(), critical=False,
                      max_tokens=int(chunks["n_tokens"].max())))
        leaks = sum(bool(p.search(t)) for t in chunks["text"] for k, p in PII_PATTERNS.items())
        res.append(_r("chunks.no_pii_leakage", leaks == 0, leaked_chunks=int(leaks)))
        orphans = set(chunks["doc_id"]) - set(documents["doc_id"]) if not documents.empty else set()
        res.append(_r("chunks.referential_integrity", not orphans, orphans=len(orphans)))
    if not calls.empty:
        res.append(_r("calls.required_fields", calls[["call_id", "agent_id", "customer_id"]].notna().all().all()))
        res.append(_r("calls.duration_positive", (calls["duration_sec"] > 0).all()))
        res.append(_r("calls.sentiment_range", calls["customer_sentiment"].between(-1, 1).all()))
        res.append(_r("calls.channel_known", calls["channel"].isin(["voice", "chat", "unknown"]).all(),
                      critical=False, unknown_share=float((calls["channel"] == "unknown").mean())))
    return res
