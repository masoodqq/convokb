"""Source connectors: everything that knows how to talk to a source system.

Each connector yields `RawRecord`s (bytes + metadata) and supports incremental
extraction through a watermark, so re-running the pipeline only pulls new or
changed data.

  * FileSystemConnector - folders / network shares / synced drives (any file type)
  * SQLConnector        - any SQLAlchemy database (Postgres, MySQL, SQL Server, SQLite...)
  * RestApiConnector    - paginated JSON HTTP APIs (cursor or `next` link pagination)
"""
from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import mimetypes
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class RawRecord:
    source: str                 # logical source name from config, e.g. "transcripts"
    source_uri: str             # where it came from
    data: bytes
    content_type: str
    extension: str
    watermark: str              # ISO timestamp (mtime / updated_at) used for incremental loads
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


class Connector(ABC):
    def __init__(self, name: str, **_):
        self.name = name

    @abstractmethod
    def extract(self, since: str | None = None) -> Iterator[RawRecord]: ...


class FileSystemConnector(Connector):
    def __init__(self, name: str, path: str, include: list[str] | None = None, **kw):
        super().__init__(name, **kw)
        self.root = Path(path)
        self.include = include or ["*"]

    def extract(self, since=None):
        if not self.root.exists():
            raise FileNotFoundError(self.root)
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or not any(fnmatch.fnmatch(p.name, pat) for pat in self.include):
                continue
            mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat()
            if since and mtime <= since:
                continue
            ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
            yield RawRecord(self.name, p.resolve().as_uri(), p.read_bytes(), ctype, p.suffix.lower(), mtime,
                            {"filename": p.name, "relative_path": p.relative_to(self.root).as_posix()})


class SQLConnector(Connector):
    """Extracts tables incrementally using an `updated_at`-style watermark column.

    Each table becomes one Parquet RawRecord (columnar, typed, compressed) which is
    the format the rest of the lake uses.
    """

    def __init__(self, name: str, url: str, tables: list[dict], **kw):
        super().__init__(name, **kw)
        from sqlalchemy import create_engine

        self.engine = create_engine(url)
        self.tables = tables

    def extract(self, since=None):
        from sqlalchemy import text

        for t in self.tables:
            table, wm = t["name"], t.get("watermark_column")
            sql = f"SELECT * FROM {table}"
            params = {}
            if wm and since:
                sql += f" WHERE {wm} > :since"
                params["since"] = since
            with self.engine.connect() as con:
                df = pd.read_sql(text(sql), con, params=params)
            if df.empty:
                continue
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            hi = str(df[wm].max()) if wm else datetime.now(timezone.utc).isoformat()
            yield RawRecord(self.name, f"{self.engine.url.render_as_string(hide_password=True)}#{table}",
                            buf.getvalue(), "application/vnd.apache.parquet", ".parquet", hi,
                            {"table": table, "rows": len(df), "primary_key": t.get("primary_key")})


class RestApiConnector(Connector):
    """Generic paginated JSON API connector with retries and bearer-token auth."""

    def __init__(self, name: str, url: str, records_path: str = "data", next_path: str = "next",
                 token: str | None = None, max_pages: int = 100, client=None, **kw):
        super().__init__(name, **kw)
        import httpx

        self.url, self.records_path, self.next_path, self.max_pages = url, records_path, next_path, max_pages
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.client = client or httpx.Client(headers=headers, timeout=30,
                                             transport=httpx.HTTPTransport(retries=3))

    def extract(self, since=None):
        url, page = self.url, 0
        params = {"updated_since": since} if since else {}
        while url and page < self.max_pages:
            resp = self.client.get(url, params=params if page == 0 else None)
            resp.raise_for_status()
            body = resp.json()
            records = body.get(self.records_path, [])
            if records:
                now = datetime.now(timezone.utc).isoformat()
                yield RawRecord(self.name, f"{url}#page={page}", json.dumps(records).encode(),
                                "application/json", ".json", now, {"page": page, "rows": len(records)})
            url, page = body.get(self.next_path), page + 1


CONNECTORS = {
    "filesystem": FileSystemConnector,
    "sql": SQLConnector,
    "rest": RestApiConnector,
}


def build_connector(cfg: dict) -> Connector:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    cfg.pop("kind", None)
    return CONNECTORS[kind](**cfg)
