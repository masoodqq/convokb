"""NLP enrichment: PII redaction, entities, key phrases, sentiment, intent, chunking.

Everything here is dependency-free and deterministic so the pipeline runs
offline in CI. Each function has a single, swappable responsibility - e.g.
`extract_entities` uses spaCy automatically when it is installed, and
sentiment/intent could be replaced with a transformer model without touching
the pipeline.
"""
from __future__ import annotations

import importlib.util
import re
from collections import Counter
from dataclasses import dataclass

# ------------------------------------------------------------- PII ----------
PII_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE": re.compile(r"(?:\+?1[ .-]?)?\(?\b\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b"),
}


def redact_pii(text: str) -> tuple[str, Counter]:
    """Replace PII with typed placeholders. Order matters: cards before phones."""
    counts: Counter = Counter()
    for label, pat in PII_PATTERNS.items():
        text, n = pat.subn(f"[{label}]", text)
        if n:
            counts[label] += n
    return text, counts


# -------------------------------------------------------- entities ----------
_MONEY = re.compile(r"(?:\$\s?\d[\d,]*(?:\.\d{2})?|\b\d[\d,]*(?:\.\d{2})?\s?(?:dollars|usd)\b)", re.IGNORECASE)
_PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|percent)\b", re.IGNORECASE)
_DURATION = re.compile(
    r"\b\d+(?:\s?(?:to|-)\s?\d+)?\s?(?:business\s)?(?:minutes?|hours?|days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
_DATA = re.compile(r"\b\d+\s?(?:GB|MB|kbps|Mbps)\b", re.IGNORECASE)
_TECH = re.compile(r"\b(?:5G|LTE|4G|SIM|eSIM|Wi-?Fi|autopay|roaming|network extender)\b", re.IGNORECASE)


def extract_entities(text: str, gazetteer: dict[str, list[str]] | None = None) -> list[dict]:
    if importlib.util.find_spec("spacy"):  # use a real NER model when available
        nlp = _spacy_model()
        if nlp is not None:
            return [{"text": e.text, "label": e.label_} for e in nlp(text).ents]
    ents: list[dict] = []
    for label, pat in (("MONEY", _MONEY), ("PERCENT", _PERCENT), ("DURATION", _DURATION),
                       ("DATA_QTY", _DATA), ("TECH", _TECH)):
        ents += [{"text": m.group(0).strip(), "label": label} for m in pat.finditer(text)]
    for label, terms in (gazetteer or {}).items():
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
                ents.append({"text": term, "label": label})
    seen, out = set(), []
    for e in ents:
        key = (e["text"].lower(), e["label"])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


_SPACY = None


def _spacy_model():
    global _SPACY
    if _SPACY is None:
        import spacy  # type: ignore

        try:
            _SPACY = spacy.load("en_core_web_sm")
        except OSError:
            _SPACY = False
    return _SPACY or None


# ------------------------------------------------------- keyphrases ---------
STOP = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these they this those
through to too under until up very was we were what when where which while who whom why will with
would you your yours yourself yourselves okay ok hi hello thanks thank please yes yeah also can't
don't i'm i've it's let's let that's you're we've we're per may must after within
""".split())


def keyphrases(text: str, top_k: int = 8) -> list[str]:
    """RAKE (Rapid Automatic Keyword Extraction): candidate phrases are runs of
    non-stopwords; score = sum(word degree / word frequency)."""
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9'-]*|[.,!?;:()\n]", text.lower())
    phrases, cur = [], []
    for w in words:
        if w in STOP or not w[0].isalpha():
            if cur:
                phrases.append(cur)
            cur = []
        else:
            cur.append(w)
    if cur:
        phrases.append(cur)
    phrases = [p for p in phrases if 1 <= len(p) <= 4 and not all(len(w) < 3 for w in p)]
    freq, deg = Counter(), Counter()
    for p in phrases:
        for w in p:
            freq[w] += 1
            deg[w] += len(p) - 1
    score = {}
    for p in phrases:
        key = " ".join(p)
        score[key] = sum((deg[w] + freq[w]) / freq[w] for w in p)
    return [k for k, _ in sorted(score.items(), key=lambda kv: -kv[1])[:top_k]]


# --------------------------------------------------------- sentiment --------
POS = {"great": 2, "thanks": 1, "thank": 1, "perfect": 2, "awesome": 2, "appreciate": 2, "helpful": 2,
       "good": 1, "excellent": 2, "working": 1, "happy": 2, "fixed": 1, "worked": 1, "love": 2}
NEG = {"frustrated": -2, "terrible": -3, "unacceptable": -3, "annoying": -2, "cancel": -1, "charged": -1,
       "twice": -1, "failed": -2, "suspended": -2, "dropped": -2, "won't": -1, "problem": -1, "bad": -2,
       "angry": -3, "worst": -3, "sorry": -1}
NEGATORS = {"not", "no", "never", "don't", "isn't", "wasn't", "didn't"}


def sentiment(text: str) -> float:
    """Lexicon sentiment with negation handling, scaled to [-1, 1]."""
    toks = re.findall(r"[a-z']+", text.lower())
    score = 0.0
    for i, t in enumerate(toks):
        v = POS.get(t, 0) + NEG.get(t, 0)
        if v and any(n in toks[max(0, i - 3):i] for n in NEGATORS):
            v = -v * 0.5
        score += v
    return max(-1.0, min(1.0, score / 4))


def sentiment_label(s: float) -> str:
    return "positive" if s > 0.15 else "negative" if s < -0.15 else "neutral"


# ------------------------------------------------------------ intent --------
INTENT_RULES = {
    "billing_dispute": ["charged twice", "duplicate charge", "refund", "dispute"],
    "roaming": ["roaming", "traveling", "abroad", "international"],
    "cancellation": ["cancel", "early termination", "terminate"],
    "device_issue": ["5g", "lte", "won't connect", "network settings", "restart"],
    "plan_upgrade": ["upgrade", "running out of data", "unlimited plus", "options"],
    "payment_issue": ["autopay", "payment", "suspended", "card"],
}


def classify_intent(text: str) -> tuple[str, float]:
    t = text.lower()
    scores = {k: sum(t.count(kw) for kw in kws) for k, kws in INTENT_RULES.items()}
    best = max(scores, key=scores.get)
    total = sum(scores.values())
    return (best, round(scores[best] / total, 2)) if total else ("other", 0.0)


# ---------------------------------------------------------- chunking --------
@dataclass
class Chunk:
    index: int
    text: str
    n_tokens: int
    meta: dict


_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _tok(s: str) -> int:
    return len(s.split())  # whitespace tokens ~ fine for budgeting; swap for tiktoken if needed


def chunk_text(text: str, max_tokens: int = 120, overlap: int = 20) -> list[Chunk]:
    """Sentence-aware greedy packing with token overlap between chunks."""
    sents = [s.strip() for s in _SENT.split(text) if s.strip()]
    chunks, cur, cur_tok = [], [], 0
    for s in sents:
        n = _tok(s)
        if cur and cur_tok + n > max_tokens:
            chunks.append(" ".join(cur))
            tail, tail_tok = [], 0  # carry trailing sentences as overlap
            for prev in reversed(cur):
                if tail_tok + _tok(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_tok += _tok(prev)
            cur, cur_tok = tail, tail_tok
        cur.append(s)
        cur_tok += n
    if cur:
        chunks.append(" ".join(cur))
    return [Chunk(i, c, _tok(c), {}) for i, c in enumerate(chunks)]


def chunk_transcript(turns: list[dict], max_tokens: int = 120, overlap_turns: int = 1) -> list[Chunk]:
    """Conversation-aware chunking: never split a speaker turn; keep turn timing."""
    chunks, cur = [], []

    def flush():
        txt = "\n".join(f"{t['speaker'].upper()}: {t['text']}" for t in cur)
        chunks.append(Chunk(len(chunks), txt, _tok(txt),
                            {"start_sec": cur[0]["start_sec"], "end_sec": cur[-1]["end_sec"],
                             "turn_range": [cur[0]["turn_index"], cur[-1]["turn_index"]]}))

    for t in turns:
        if cur and sum(_tok(x["text"]) for x in cur) + _tok(t["text"]) > max_tokens:
            flush()
            cur = cur[-overlap_turns:] if overlap_turns else []
        cur.append(t)
    if cur:
        flush()
    return chunks
