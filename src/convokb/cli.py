"""Command line entry point.

    python -m convokb.cli ingest   [--config config/local.yaml] [--source transcripts] [--full-refresh]
    python -m convokb.cli search   "can I get the termination fee waived?" [--type policy] [--k 5]
    python -m convokb.cli analytics intent_summary
    python -m convokb.cli sql      "SELECT intent, count(*) FROM fact_call GROUP BY 1"
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from . import analytics
from .config import Settings
from .pipeline import Pipeline
from .search import KnowledgeBase


def main(argv=None):
    ap = argparse.ArgumentParser("convokb")
    ap.add_argument("--config", default="config/local.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="run the ETL pipeline (incremental by default)")
    ing.add_argument("--source", action="append", help="limit to source name(s)")
    ing.add_argument("--full-refresh", action="store_true")

    se = sub.add_parser("search", help="hybrid search over the knowledge base")
    se.add_argument("query")
    se.add_argument("--k", type=int, default=5)
    se.add_argument("--type", help="filter by doc_type (transcript, article, policy, catalog_record)")
    se.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "lexical"])

    an = sub.add_parser("analytics", help="DuckDB queries directly on the lake")
    an.add_argument("name", choices=list(analytics.QUERIES))

    sq = sub.add_parser("sql", help="run SQL against the warehouse")
    sq.add_argument("query")

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings.load(a.config)
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 60)

    if a.cmd == "analytics":
        print(analytics.run(settings.lake["root"], a.name).to_string(index=False))
        return

    p = Pipeline(settings)
    if a.cmd == "ingest":
        st = p.run(only=a.source, full_refresh=a.full_refresh)
        print(json.dumps(st.as_dict(), indent=2))
    elif a.cmd == "search":
        filters = {"doc_type": a.type} if a.type else None
        for i, h in enumerate(KnowledgeBase(p).search(a.query, a.k, filters, a.mode), 1):
            print(f"\n[{i}] {h['doc_type']:<14} {h['title']}   rrf={h['rrf']} "
                  f"vec={h.get('vector_score', '-')} bm25={h.get('bm25_score', '-')}")
            print("    " + h["text"].replace("\n", "\n    ")[:400])
    elif a.cmd == "sql":
        print(p.wh.query(a.query).to_string(index=False))


if __name__ == "__main__":
    main()
