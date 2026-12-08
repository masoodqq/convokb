"""Cloud backends exercised against in-process fakes (moto for S3, mongomock for
MongoDB, Qdrant's in-memory mode) so CI needs no network or docker."""
import numpy as np
import pytest

moto = pytest.importorskip("moto")


def test_s3_object_store_roundtrip():
    from convokb.storage import S3ObjectStore

    with moto.mock_aws():
        s = S3ObjectStore(bucket="lake", prefix="convokb", region="us-east-1")
        uri = s.put("bronze/source=x/a.json", b"{}", "application/json")
        assert uri == "s3://lake/convokb/bronze/source=x/a.json"
        assert s.exists("bronze/source=x/a.json") and not s.exists("nope")
        assert s.get("bronze/source=x/a.json") == b"{}"
        assert list(s.list("bronze/")) == ["bronze/source=x/a.json"]


def test_mongo_docstore(monkeypatch):
    mongomock = pytest.importorskip("mongomock")
    import pymongo

    monkeypatch.setattr(pymongo, "MongoClient", mongomock.MongoClient)
    from convokb.docstore import MongoDocStore

    d = MongoDocStore("mongodb://fake")
    d.upsert_many("documents", [{"_id": "1", "doc_type": "policy"}, {"_id": "2", "doc_type": "article"}])
    d.upsert("documents", {"_id": "1", "doc_type": "transcript"})
    assert d.count("documents") == 2 and d.get("documents", "1")["doc_type"] == "transcript"
    assert [x["_id"] for x in d.find("documents", {"doc_type": "article"})] == ["2"]


def test_qdrant_vectorstore_upsert_filter_delete():
    pytest.importorskip("qdrant_client")
    from convokb.vectorstore import QdrantStore

    vs = QdrantStore(url=":memory:", collection="kb", dim=4)
    v = np.eye(4, dtype=np.float32)
    vs.upsert(["a", "b", "c"], v[:3], [{"doc_id": "d1", "doc_type": "policy"},
                                        {"doc_id": "d1", "doc_type": "policy"},
                                        {"doc_id": "d2", "doc_type": "article"}])
    vs.upsert(["a"], v[:1], [{"doc_id": "d1", "doc_type": "policy"}])        # idempotent
    assert vs.count() == 3
    assert vs.search(v[2], k=1)[0]["id"] == "c"
    assert all(h["payload"]["doc_type"] == "policy" for h in vs.search(v[2], k=3, filters={"doc_type": "policy"}))
    vs.delete_by_doc("d1")
    assert vs.count() == 1
