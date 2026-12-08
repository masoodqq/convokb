"""Object-storage abstraction for the data lake.

One interface, three backends:
  * LocalObjectStore  - filesystem (dev / CI / laptop demo)
  * S3ObjectStore     - AWS S3 or any S3-compatible store (MinIO in docker-compose)
  * AzureBlobStore    - Azure Blob Storage / ADLS Gen2

Pipeline code only ever talks to `ObjectStore`, so moving from laptop to AWS
or Azure is a config change, not a code change.
"""
from __future__ import annotations

import io
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path


class ObjectStore(ABC):
    uri_prefix: str = ""

    @abstractmethod
    def put(self, key: str, data: bytes, content_type: str | None = None) -> str: ...

    @abstractmethod
    def get(self, key: str) -> bytes: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def list(self, prefix: str = "") -> Iterator[str]: ...

    def uri(self, key: str) -> str:
        return f"{self.uri_prefix}{key}"


class LocalObjectStore(ObjectStore):
    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.uri_prefix = f"{self.root}/"

    def _p(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError(f"key escapes lake root: {key}")
        return p

    def put(self, key, data, content_type=None):
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)  # atomic rename -> readers never see partial files
        return self.uri(key)

    def get(self, key):
        return self._p(key).read_bytes()

    def exists(self, key):
        return self._p(key).exists()

    def list(self, prefix=""):
        base = self.root
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".tmp"):
                k = p.relative_to(base).as_posix()
                if k.startswith(prefix):
                    yield k


class S3ObjectStore(ObjectStore):
    """Works with AWS S3 and MinIO (set endpoint_url)."""

    def __init__(self, bucket: str, prefix: str = "", endpoint_url: str | None = None,
                 region: str | None = None, **kwargs):
        import boto3

        self.bucket, self.prefix = bucket, prefix.strip("/")
        self.s3 = boto3.client("s3", endpoint_url=endpoint_url or None, region_name=region or None, **kwargs)
        self.uri_prefix = f"s3://{bucket}/{self.prefix + '/' if self.prefix else ''}"
        try:
            self.s3.head_bucket(Bucket=bucket)
        except Exception:
            self.s3.create_bucket(Bucket=bucket)

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key, data, content_type=None):
        extra = {"ContentType": content_type} if content_type else {}
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=data, **extra)
        return self.uri(key)

    def get(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()

    def exists(self, key):
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:
            return False

    def list(self, prefix=""):
        pag = self.s3.get_paginator("list_objects_v2")
        strip = len(self.prefix) + 1 if self.prefix else 0
        for page in pag.paginate(Bucket=self.bucket, Prefix=self._k(prefix)):
            for obj in page.get("Contents", []):
                yield obj["Key"][strip:]


class AzureBlobStore(ObjectStore):
    def __init__(self, container: str, connection_string: str, prefix: str = ""):
        from azure.storage.blob import BlobServiceClient  # optional dependency

        svc = BlobServiceClient.from_connection_string(connection_string)
        self.cc = svc.get_container_client(container)
        if not self.cc.exists():
            self.cc.create_container()
        self.prefix = prefix.strip("/")
        self.uri_prefix = f"azure://{container}/{self.prefix + '/' if self.prefix else ''}"

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key, data, content_type=None):
        from azure.storage.blob import ContentSettings

        cs = ContentSettings(content_type=content_type) if content_type else None
        self.cc.upload_blob(self._k(key), io.BytesIO(data), overwrite=True, content_settings=cs)
        return self.uri(key)

    def get(self, key):
        return self.cc.download_blob(self._k(key)).readall()

    def exists(self, key):
        return self.cc.get_blob_client(self._k(key)).exists()

    def list(self, prefix=""):
        strip = len(self.prefix) + 1 if self.prefix else 0
        for b in self.cc.list_blobs(name_starts_with=self._k(prefix)):
            yield b.name[strip:]


def build_object_store(cfg: dict) -> ObjectStore:
    kind = cfg.get("backend", "local")
    opts = {k: v for k, v in cfg.items() if k != "backend"}
    if kind == "local":
        return LocalObjectStore(**opts)
    if kind == "s3":
        return S3ObjectStore(**opts)
    if kind == "azure":
        return AzureBlobStore(**opts)
    raise ValueError(f"unknown lake backend: {kind}")
