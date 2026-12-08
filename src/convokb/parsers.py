"""Document processing: turn raw bytes of any format into clean text + structure.

Supported: PDF, DOCX, HTML, Markdown, TXT, call-transcript JSON, generic JSON
records (API payloads) and Parquet tables (database extracts).
Unparseable inputs raise `ParseError` and are routed to a dead-letter area by
the pipeline instead of crashing the run.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

import pandas as pd


class ParseError(Exception):
    pass


@dataclass
class Document:
    doc_id: str
    source: str
    source_uri: str
    doc_type: str                      # transcript | article | policy | catalog_record
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    turns: list[dict] | None = None    # transcripts only: speaker-attributed utterances


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    primary_key: str | None


def stable_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


# ----------------------------------------------------------------- HTML -----
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript"}
    BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> tuple[str, str]:
    p = _TextExtractor()
    p.feed(raw)
    return p.title.strip(), normalize_ws("".join(p.parts))


# ------------------------------------------------------------- helpers ------
def normalize_ws(text: str) -> str:
    text = text.replace(" ", " ").replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def markdown_to_text(raw: str) -> tuple[str, str]:
    m = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
    title = m.group(1).strip() if m else ""
    text = re.sub(r"^#+\s*", "", raw, flags=re.MULTILINE)
    text = re.sub(r"[*_`]{1,3}([^*_`]+)[*_`]{1,3}", r"\1", text)      # emphasis / code
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)               # links
    return title, normalize_ws(text)


def pdf_to_text(data: bytes) -> tuple[str, str, int]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [p.extract_text() or "" for p in reader.pages]
    text = normalize_ws("\n\n".join(pages))
    if not text:
        raise ParseError("PDF has no extractable text layer (scanned?) - route to OCR")
    meta_title = (reader.metadata.title or "") if reader.metadata else ""
    title = meta_title if meta_title.lower() not in ("", "untitled") else text.split("\n")[0]
    return title, text, len(pages)


def docx_to_text(data: bytes) -> tuple[str, str]:
    import docx

    d = docx.Document(io.BytesIO(data))
    paras = [p.text for p in d.paragraphs if p.text.strip()]
    title = next((p.text for p in d.paragraphs if p.style.name.lower().startswith(("heading", "title"))),
                 paras[0] if paras else "")
    return title, normalize_ws("\n\n".join(paras))


# ----------------------------------------------------------- dispatcher -----
def parse(rec) -> list[Document] | Table:
    """Parse a RawRecord into Documents (unstructured) or a Table (structured)."""
    ext = rec.extension
    base_meta = {**rec.metadata, "sha256": rec.sha256, "ingested_watermark": rec.watermark}
    try:
        if ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(rec.data))
            return Table(rec.metadata["table"], df, rec.metadata.get("primary_key"))

        if ext == ".json":
            obj = json.loads(rec.data)
            if isinstance(obj, dict) and "turns" in obj:
                return [_parse_transcript(rec, obj, base_meta)]
            records = obj if isinstance(obj, list) else obj.get("data", [obj])
            return [_verbalize_record(rec, r, base_meta) for r in records]

        text_raw = rec.data.decode("utf-8", errors="replace")
        if ext in (".html", ".htm"):
            title, text = html_to_text(text_raw)
            return [_doc(rec, "article", title, text, base_meta)]
        if ext in (".md", ".markdown"):
            title, text = markdown_to_text(text_raw)
            return [_doc(rec, "article", title, text, base_meta)]
        if ext == ".txt":
            return [_doc(rec, "article", rec.metadata.get("filename", ""), normalize_ws(text_raw), base_meta)]
        if ext == ".pdf":
            title, text, n = pdf_to_text(rec.data)
            return [_doc(rec, "policy", title, text, {**base_meta, "pages": n})]
        if ext == ".docx":
            title, text = docx_to_text(rec.data)
            return [_doc(rec, "policy", title, text, base_meta)]
    except ParseError:
        raise
    except Exception as e:
        raise ParseError(f"{type(e).__name__}: {e}") from e
    raise ParseError(f"unsupported file type: {ext}")


def _doc(rec, doc_type, title, text, meta) -> Document:
    if not text:
        raise ParseError("empty document after text extraction")
    return Document(stable_id(rec.source, rec.source_uri), rec.source, rec.source_uri, doc_type,
                    title.strip() or rec.metadata.get("filename", ""), text, meta)


def _parse_transcript(rec, obj: dict, meta: dict) -> Document:
    required = {"call_id", "turns"}
    if missing := required - obj.keys():
        raise ParseError(f"transcript missing fields: {missing}")
    turns = [
        {"turn_index": i, "speaker": str(t.get("speaker", "unknown")).lower(),
         "start_sec": float(t.get("start_sec", 0)), "end_sec": float(t.get("end_sec", 0)),
         "text": normalize_ws(t.get("text", ""))}
        for i, t in enumerate(obj["turns"])
    ]
    text = "\n".join(f"{t['speaker'].upper()}: {t['text']}" for t in turns)
    call_meta = {k: obj.get(k) for k in ("call_id", "started_at", "agent_id", "customer_id", "language", "resolved")}
    call_meta["channel"] = obj.get("channel") or "unknown"      # schema drift: default missing fields
    call_meta["duration_sec"] = max((t["end_sec"] for t in turns), default=0.0)
    return Document(stable_id(rec.source, obj["call_id"]), rec.source, rec.source_uri, "transcript",
                    f"Call {obj['call_id']}", text, {**meta, **call_meta}, turns)


def _verbalize_record(rec, r: dict, meta: dict) -> Document:
    """Structured record -> natural-language text so it is searchable in the KB."""
    rid = str(r.get("id") or r.get("plan_id") or stable_id(json.dumps(r, sort_keys=True)))
    name = r.get("name", rid)
    facts = "; ".join(f"{k.replace('_', ' ')}: {'unlimited' if v is None else v}" for k, v in r.items())
    return Document(stable_id(rec.source, rid), rec.source, rec.source_uri, "catalog_record", str(name),
                    f"{name}. {facts}.", {**meta, "record": r})
