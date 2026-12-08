"""Relational warehouse (SQL) access: schema bootstrap, idempotent upserts,
lineage / ingestion log and incremental watermarks. Works on SQLite and
PostgreSQL through SQLAlchemy Core."""
from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import MetaData, Table, create_engine, text

SCHEMA = Path(__file__).with_name("schema.sql")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Warehouse:
    def __init__(self, url: str):
        if url.startswith("sqlite:///"):
            Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, future=True)
        self.dialect = self.engine.dialect.name
        self._bootstrap()
        self.meta = MetaData()
        self.meta.reflect(self.engine)

    def _bootstrap(self):
        import re

        ddl = re.sub(r"--[^\n]*", "", SCHEMA.read_text())  # strip comments, then split statements
        with self.engine.begin() as c:
            for stmt in (s.strip() for s in ddl.split(";")):
                if stmt:
                    c.execute(text(stmt))

    # ---------------------------------------------------------- upserts -----
    def upsert(self, table: str, rows: Iterable[dict], key: str | list[str]) -> int:
        rows = list(rows)
        if not rows:
            return 0
        keys = [key] if isinstance(key, str) else key
        t: Table = self.meta.tables[table]
        cols = {c.name for c in t.columns}
        rows = [{k: v for k, v in r.items() if k in cols} for r in rows]
        if self.dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        else:
            from sqlalchemy.dialects.sqlite import insert
        stmt = insert(t)
        update = {c: stmt.excluded[c] for c in rows[0] if c not in keys}
        stmt = stmt.on_conflict_do_update(index_elements=keys, set_=update) if update else \
            stmt.on_conflict_do_nothing(index_elements=keys)
        with self.engine.begin() as c:
            for s in range(0, len(rows), 500):
                c.execute(stmt, rows[s:s + 500])
        return len(rows)

    def upsert_df(self, table: str, df: pd.DataFrame, key) -> int:
        df = df.astype(object).where(pd.notna(df), None)
        return self.upsert(table, df.to_dict("records"), key)

    def delete_where(self, table: str, column: str, value) -> None:
        with self.engine.begin() as c:
            c.execute(text(f"DELETE FROM {table} WHERE {column} = :v"), {"v": value})

    # ---------------------------------------------- lineage & state ---------
    def seen(self, sha256: str) -> bool:
        with self.engine.connect() as c:
            return c.execute(text("SELECT 1 FROM ingestion_log WHERE sha256=:s AND status='processed'"),
                             {"s": sha256}).first() is not None

    def log_ingestion(self, **row):
        self.upsert("ingestion_log", [{**row, "ingested_at": utcnow()}], "sha256")

    def get_watermark(self, source: str) -> str | None:
        with self.engine.connect() as c:
            r = c.execute(text("SELECT watermark FROM source_watermarks WHERE source=:s"), {"s": source}).first()
        return r[0] if r else None

    def set_watermark(self, source: str, wm: str):
        self.upsert("source_watermarks", [{"source": source, "watermark": wm, "updated_at": utcnow()}], "source")

    def start_run(self, run_id: str):
        self.upsert("pipeline_runs", [{"run_id": run_id, "started_at": utcnow(), "status": "running"}], "run_id")

    def finish_run(self, run_id: str, status: str, stats: dict):
        with self.engine.begin() as c:
            c.execute(text("UPDATE pipeline_runs SET finished_at=:f, status=:s, stats_json=:j WHERE run_id=:r"),
                      {"f": utcnow(), "s": status, "j": json.dumps(stats), "r": run_id})

    def query(self, sql: str, **params) -> pd.DataFrame:
        with self.engine.connect() as c:
            return pd.read_sql(text(sql), c, params=params)
