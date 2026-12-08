import json

import httpx
import pytest

from convokb.connectors import RawRecord, RestApiConnector
from convokb.parsers import ParseError, Table, html_to_text, parse


def rec(data: bytes, ext: str, **meta) -> RawRecord:
    return RawRecord("test", f"file:///x{ext}", data, "x", ext, "2026-01-01T00:00:00", meta)


def test_html_strips_boilerplate():
    title, text = html_to_text("<html><head><title>T</title><script>evil()</script></head>"
                               "<body><nav>menu</nav><h1>Head</h1><p>Body text</p><footer>c</footer></body></html>")
    assert title == "T" and "Body text" in text and "evil" not in text and "menu" not in text


def test_transcript_parsing_defaults_missing_channel():
    obj = {"call_id": "C1", "agent_id": "A", "customer_id": "U",
           "turns": [{"speaker": "Customer", "start_sec": 0, "end_sec": 2.5, "text": "hi  there"}]}
    [doc] = parse(rec(json.dumps(obj).encode(), ".json"))
    assert doc.doc_type == "transcript"
    assert doc.metadata["channel"] == "unknown" and doc.metadata["duration_sec"] == 2.5
    assert doc.turns[0]["speaker"] == "customer" and doc.turns[0]["text"] == "hi there"


def test_corrupt_and_unsupported_inputs_raise_parse_error():
    with pytest.raises(ParseError):
        parse(rec(b'{"turns": [', ".json"))
    with pytest.raises(ParseError):
        parse(rec(b"\x00\x01", ".bin"))
    with pytest.raises(ParseError):
        parse(rec(json.dumps({"turns": []}).encode(), ".json"))  # missing call_id


def test_api_records_are_verbalized():
    payload = {"data": [{"plan_id": "P1", "name": "Gold", "data_gb": None}]}
    [doc] = parse(rec(json.dumps(payload).encode(), ".json"))
    assert doc.doc_type == "catalog_record" and "data gb: unlimited" in doc.text


def test_parquet_becomes_table():
    import io

    import pandas as pd

    buf = io.BytesIO()
    pd.DataFrame({"id": [1, 2]}).to_parquet(buf)
    out = parse(rec(buf.getvalue(), ".parquet", table="t", primary_key="id"))
    assert isinstance(out, Table) and len(out.df) == 2


def test_rest_connector_follows_pagination():
    pages = {"https://api/x": {"data": [{"id": 1}], "next": "https://api/x?p=2"},
             "https://api/x?p=2": {"data": [{"id": 2}], "next": None}}
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=pages[str(r.url).split("&")[0]
                                                                              .replace("?updated_since=None", "")]))
    conn = RestApiConnector("api", "https://api/x", client=httpx.Client(transport=transport))
    recs = list(conn.extract())
    assert [json.loads(r.data)[0]["id"] for r in recs] == [1, 2]
