"""Typed configuration loaded from YAML with ${ENV_VAR} interpolation."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def _interpolate(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


@dataclass
class Settings:
    lake: dict[str, Any]                       # object store backend for the data lake
    warehouse_url: str                         # SQLAlchemy URL (sqlite / postgres)
    docstore: dict[str, Any]                   # NoSQL backend (local json / mongodb)
    vectorstore: dict[str, Any]                # local / qdrant / pgvector
    embedder: dict[str, Any]                   # hashing / sentence-transformers
    chunking: dict[str, Any] = field(default_factory=lambda: {"max_tokens": 120, "overlap": 20})
    sources: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Settings:
        raw = _interpolate(yaml.safe_load(Path(path).read_text()))
        return cls(**raw)
