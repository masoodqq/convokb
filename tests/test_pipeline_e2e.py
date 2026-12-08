"""End-to-end: generate sample data, run the pipeline twice, verify every store."""
import subprocess
import sys
import time
from pathlib import Path

import pytest

from convokb.config import Settings
from convokb.pipeline import Pipeline
from convokb.search import KnowledgeBase

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    data = tmp / "sample_data"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_sample_data.py"), str(data)], check=True)
    cfg = Settings.load(ROOT / "config" / "local.yaml")
    cfg.lake["root"] = str(tmp / "lake")
    cfg.warehouse_url = f"sqlite:///{tmp / 'wh.db'}"
    cfg.docstore["path"] = str(tmp / "docs")
    cfg.vectorstore["path"] = str(tmp / "vec")
    for s in cfg.sources:
        if "path" in s:
            s["path"] = str(data / Path(s["path"]).name)
        if s["type"] == "sql":
            s["url"] = f"sqlite:///{data / 'crm' / 'crm.db'}"
    p = Pipeline(cfg)
    first = p.run()
    return p, first, data


def test_first_run_loads_everything(env):
    p, st, _ = env
    assert st.quality_failed == 0
    assert st.dead_letters == 1                      # the deliberately corrupt transcript
    assert st.documents == 42 and st.vectors == st.chunks > st.documents
    assert st.table_rows["dim_customer"] == 40 and st.table_rows["dim_plan"] == 4
    assert p.vectors.count() == st.chunks
    assert p.docs.count("documents") == 42
    assert p.wh.query("SELECT count(*) n FROM fact_call")["n"][0] == 30


def test_pii_never_reaches_serving_layers(env):
    p, _, _ = env
    text = " ".join(p.wh.query("SELECT text FROM kb_chunks")["text"])
    assert "@example.com" not in text
    assert "email" not in p.wh.query("SELECT * FROM dim_customer LIMIT 1").columns  # hashed instead


def test_rerun_is_incremental_and_idempotent(env):
    p, first, _ = env
    st = p.run()
    assert st.extracted == 0 and st.documents == 0
    assert p.vectors.count() == first.chunks


def test_changed_document_replaces_its_chunks(env):
    p, _, data = env
    time.sleep(1.1)
    f = data / "knowledge" / "5g-troubleshooting.md"
    f.write_text(f.read_text() + "\nNew: customers with 5G issues get a $5 loyalty discount.\n")
    st = p.run(only=["knowledge"])
    assert st.documents == 1
    assert p.vectors.count() == p.wh.query("SELECT count(*) n FROM kb_chunks")["n"][0]  # stores stay in sync
    kb = KnowledgeBase(p)
    hit = kb.search("5G loyalty discount", k=1)[0]
    assert "discount" in hit["text"] and hit["doc_type"] == "article"
    dup = p.wh.query("SELECT doc_id, chunk_index, count(*) n FROM kb_chunks GROUP BY 1,2 HAVING count(*) > 1")
    assert dup.empty


def test_hybrid_search_with_filters(env):
    p, _, _ = env
    kb = KnowledgeBase(p)
    hits = kb.search("early termination fee waived coverage", k=3, filters={"doc_type": "policy"})
    assert hits and all(h["doc_type"] == "policy" for h in hits)
    assert "Termination" in hits[0]["title"]
