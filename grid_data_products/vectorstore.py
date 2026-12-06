"""Deterministic local embeddings + a pgvector-shaped vector store.

The AI layer needs embeddings and a vector database, and it needs them
to run anywhere with zero network access and zero model downloads - the
same constraint the rest of this platform is built under. So:

* Embeddings are **feature-hashed bag-of-words vectors** (fixed 1024-dim,
  signed hashing, stopwords removed, tokens weighted by corpus IDF,
  L2-normalised). They are a retrieval stand-in, not a neural embedding
  model, and are labelled as such everywhere. Retrieval quality is
  measured by the frozen eval in ``eval_ai/`` - the eval, not the
  embedding brand, is the claim.
* The vector store keeps the exact contract pgvector exposes - cosine
  distance over fixed-dimension vectors attached to chunk records - and
  the ingestion path **generates real pgvector SQL** (schema + INSERTs,
  see ``to_pgvector_sql``) so the same chunks can be loaded into a real
  Postgres + pgvector database unchanged. The executable engine in this
  repo is the in-process cosine index; no live Postgres is claimed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

DIM = 1024
_TOKEN = re.compile(r"[a-z0-9]+")
_HOUR = re.compile(r"\d{4}-\d{2}-\d{2}t\d{2}")

STOPWORDS = frozenset(
    "a an the is are was were be been what which who whom whose when where why how "
    "many much does do did have has had of in on at to for by with and or it its "
    "this that these those i you he she we they me him her us them my your his their our".split()
)


def _stem(token: str) -> str:
    """Crude suffix stripping - consistency between corpus and query is
    what matters, not linguistic correctness (owns/owned both become
    'own'; events becomes 'event' on both sides)."""
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = [_stem(t) for t in _TOKEN.findall(lowered) if t not in STOPWORDS]
    # The full hour stamp is the single most discriminative feature in
    # this corpus; keep it as one token so an hour question matches
    # exactly one chunk.
    tokens.extend(f"hour:{m}" for m in _HOUR.findall(lowered))
    return tokens


def embed(text: str, idf: dict[str, float] | None = None) -> list[float]:
    """Feature-hashed, IDF-weighted embedding of ``text``.

    With an IDF table (the query side), tokens the corpus never saw get
    weight 0 - they carry no retrieval signal, only hash-collision
    noise.
    """
    vec = [0.0] * DIM
    for token in tokenize(text):
        digest = hashlib.md5(token.encode()).digest()
        bucket = int.from_bytes(digest[:2], "little") % DIM
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        weight = 1.0 if idf is None else idf.get(token, 0.0)
        vec[bucket] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class VectorIndex:
    """In-process cosine index over chunk records (pgvector-shaped).

    Add chunks, then call :meth:`finalize` once: it computes corpus IDF
    and embeds every chunk. ``search`` embeds the query with the same
    IDF, so scores are comparable across the corpus.
    """

    def __init__(self):
        self.chunks: list[dict] = []
        self.idf: dict[str, float] = {}
        self._finalized = False

    def add(self, chunk_id: str, text: str, answer_text: str, metadata: dict) -> None:
        self.chunks.append(
            {"chunk_id": chunk_id, "text": text, "answer_text": answer_text,
             "metadata": metadata, "embedding": None}
        )
        self._finalized = False

    def finalize(self) -> None:
        df: dict[str, int] = {}
        for c in self.chunks:
            for token in set(tokenize(c["text"])):
                df[token] = df.get(token, 0) + 1
        n = len(self.chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
        for c in self.chunks:
            c["embedding"] = embed(c["text"], self.idf)
        self._finalized = True

    def search(self, query: str, k: int = 4, candidates: list[dict] | None = None) -> list[dict]:
        if not self._finalized:
            self.finalize()
        q = embed(query, self.idf)
        pool = self.chunks if candidates is None else candidates
        scored = [
            {"chunk_id": c["chunk_id"], "score": round(cosine(q, c["embedding"]), 4),
             "answer_text": c["answer_text"], "metadata": c["metadata"]}
            for c in pool
        ]
        scored.sort(key=lambda r: (-r["score"], r["chunk_id"]))
        return scored[:k]

    def __len__(self) -> int:
        return len(self.chunks)

    # -- persistence ------------------------------------------------------
    def save(self, path: str | Path) -> None:
        if not self._finalized:
            self.finalize()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"idf": self.idf, "chunks": self.chunks}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        data = json.loads(Path(path).read_text())
        idx = cls()
        idx.idf = data["idf"]
        idx.chunks = data["chunks"]
        idx._finalized = True
        return idx

    # -- pgvector ingestion path ------------------------------------------
    def to_pgvector_sql(self) -> str:
        """Real pgvector DDL + INSERTs for these exact chunks.

        This is the production-shaped ingestion artifact: run it against
        Postgres with the pgvector extension and the index above becomes
        ``ORDER BY embedding <=> query``. Generated, committed, and
        syntax-checked in tests; a live Postgres run is not claimed.
        """
        if not self._finalized:
            self.finalize()
        lines = [
            "-- Grid Data Products - AI layer vector ingestion (pgvector)",
            "-- Generated by grid_data_products.vectorstore.VectorIndex.to_pgvector_sql",
            "CREATE EXTENSION IF NOT EXISTS vector;",
            "DROP TABLE IF EXISTS ai_chunks;",
            f"""CREATE TABLE ai_chunks (
  chunk_id   TEXT PRIMARY KEY,
  product    TEXT NOT NULL,
  kind       TEXT NOT NULL,
  text       TEXT NOT NULL,
  answer_text TEXT NOT NULL,
  metadata   JSONB NOT NULL DEFAULT '{{}}',
  embedding  vector({DIM}) NOT NULL
);""",
            "CREATE INDEX ai_chunks_embedding_idx ON ai_chunks "
            "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);",
        ]
        for c in self.chunks:
            vec = "[" + ",".join(f"{v:.6f}" for v in c["embedding"]) + "]"
            meta = json.dumps(c["metadata"]).replace("'", "''")
            text = c["text"].replace("'", "''")
            answer = c["answer_text"].replace("'", "''")
            lines.append(
                "INSERT INTO ai_chunks (chunk_id, product, kind, text, answer_text, metadata, embedding) VALUES ("
                f"'{c['chunk_id']}', '{c['metadata'].get('product', '')}', '{c['metadata'].get('kind', '')}', "
                f"'{text}', '{answer}', '{meta}'::jsonb, '{vec}'::vector);"
            )
        return "\n".join(lines) + "\n"
