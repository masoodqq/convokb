"""Text embedders.

* HashingEmbedder - stateless, offline, deterministic. Hashes word unigrams/bigrams
  and character n-grams into a sparse space, then projects to a dense vector with a
  fixed-seed random projection (Johnson-Lindenstrauss). Because it is stateless it
  supports true incremental indexing - no refit when new documents arrive.
* SentenceTransformerEmbedder - semantic embeddings (e.g. all-MiniLM-L6-v2, 384-d)
  for production quality. Same interface, chosen in config.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    dim: int
    name: str

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 384, n_features: int = 2**18, seed: int = 7):
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.random_projection import SparseRandomProjection

        self.dim, self.name = dim, f"hashing-rp-{dim}"
        self.word = HashingVectorizer(n_features=n_features, ngram_range=(1, 2), stop_words="english",
                                      alternate_sign=False, norm="l2")
        self.char = HashingVectorizer(n_features=n_features, analyzer="char_wb", ngram_range=(3, 5),
                                      alternate_sign=False, norm="l2")
        self.proj = SparseRandomProjection(n_components=dim, dense_output=True, random_state=seed)
        self.proj.fit(np.zeros((1, n_features)))  # fit only fixes the random matrix shape

    def embed(self, texts):
        x = 0.7 * self.word.transform(texts) + 0.3 * self.char.transform(texts)
        v = np.asarray(self.proj.transform(x), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name, self.batch_size = model, batch_size

    def embed(self, texts):
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)


def build_embedder(cfg: dict) -> Embedder:
    cfg = dict(cfg)
    kind = cfg.pop("type", "hashing")
    return {"hashing": HashingEmbedder, "sentence-transformers": SentenceTransformerEmbedder}[kind](**cfg)
