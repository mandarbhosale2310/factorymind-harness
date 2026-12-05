"""Hybrid SOP retrieval: Qdrant dense vectors + BM25 lexical scoring, fused with RRF.

Three ranked lists are fused with Reciprocal Rank Fusion (``score = sum w / (k + rank)``):

1. **dense**: cosine similarity in Qdrant (semantic match).
2. **bm25**: Okapi BM25 over a SKU-preserving tokenizer (lexical match).
3. **exact**: chunks whose extracted identifiers contain an identifier from the query
   (e.g. ``BRG-7208-C3``), ordered by BM25.

Why the exact list carries weight 2: with plain RRF, a chunk ranked #1 lexically but missed
by the embedder can lose to a chunk that is merely good on both lists. With weight 2, an exact
identifier hit scores at least ``2/(k+1)``, the most any non-exact chunk can get from the two
other lists combined, plus a strictly positive BM25 term (it contains the query's tokens). So
an exact part-number / kit-number match always ranks first, whatever the dense ranking.
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Final, Protocol

import yaml
from opentelemetry import trace
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

_tracer = trace.get_tracer("factorymind.retrieval")

SopId = Annotated[str, Field(pattern=r"^SOP-CNC-\d{3}$")]

#: Part numbers, kit numbers, alarm codes, SOP ids: ``BRG-7208-C3``, ``LOTO-CNC-04``.
IDENT_RE: Final = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,8}(?:-[A-Z0-9]{1,4})?\b")
_TOKEN_RE: Final = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")

RRF_K: Final = 60
EXACT_MATCH_WEIGHT: Final = 2.0
_CHUNK_NAMESPACE: Final = uuid.UUID("6f1c3a52-7d1e-4b0a-9a51-3c1f2e0d9b77")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SopChunk(_Strict):
    chunk_id: uuid.UUID
    sop_id: SopId
    title: str = Field(min_length=1)
    section: str = Field(min_length=1)
    text: str = Field(min_length=1)
    safety_critical: bool
    identifiers: tuple[str, ...]


class RetrievalQuery(_Strict):
    text: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(_Strict):
    chunk: SopChunk
    rrf_score: float = Field(gt=0)
    dense_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    exact_rank: int | None = Field(default=None, ge=1)


# --------------------------------------------------------------------------------- parsing


class _FrontMatter(BaseModel):
    # extra="ignore": SOP front-matter carries governance fields retrieval does not need.
    model_config = ConfigDict(extra="ignore", frozen=True)

    sop_id: SopId
    title: str
    safety_critical: bool = False


def extract_identifiers(text: str) -> tuple[str, ...]:
    return tuple(sorted(set(IDENT_RE.findall(text))))


def _split_front_matter(raw: str, source: Path) -> tuple[_FrontMatter, str]:
    parts = raw.split("---", 2)
    if not raw.startswith("---") or len(parts) < 3:
        raise ValueError(f"{source.name}: missing YAML front-matter")
    meta: Any = yaml.safe_load(parts[1])
    return _FrontMatter.model_validate(meta), parts[2]


def parse_sop(raw: str, source: Path) -> tuple[SopChunk, ...]:
    """Split one SOP into ``## `` sections; tables stay inside their section."""
    meta, body = _split_front_matter(raw, source)
    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for line in body.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif not line.startswith("# "):  # the H1 repeats the title
            sections[-1][1].append(line)

    chunks: list[SopChunk] = []
    for heading, lines in sections:
        content = "\n".join(lines).strip()
        if not content:
            continue
        text = f"{meta.sop_id} {meta.title} - {heading}\n{content}"
        chunks.append(
            SopChunk(
                chunk_id=uuid.uuid5(_CHUNK_NAMESPACE, f"{meta.sop_id}#{len(chunks)}"),
                sop_id=meta.sop_id,
                title=meta.title,
                section=heading,
                text=text,
                safety_critical=meta.safety_critical,
                identifiers=extract_identifiers(text),
            )
        )
    return tuple(chunks)


def load_sop_chunks(sop_dir: Path) -> tuple[SopChunk, ...]:
    files = sorted(sop_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no SOP markdown files in {sop_dir}")
    return tuple(c for f in files for c in parse_sop(f.read_text(encoding="utf-8"), f))


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; hyphenated identifiers kept whole *and* split into their parts."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        parts = re.split(r"[-./]", tok)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p)
    return tokens


# ---------------------------------------------------------------------------------- fusion


def rrf_fuse(
    ranked_lists: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Weighted Reciprocal Rank Fusion. Ties break by best single rank, then by id."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("one weight per ranked list")
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    for ranked, weight in zip(ranked_lists, weights, strict=True):
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            best[doc_id] = min(best.get(doc_id, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best[kv[0]], kv[0]))


# -------------------------------------------------------------------------------- embedders


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX sentence embeddings via fastembed (default ``BAAI/bge-small-en-v1.5``)."""

    def __init__(
        self, model_name: str = "BAAI/bge-small-en-v1.5", cache_dir: Path | None = None
    ) -> None:
        from fastembed import TextEmbedding  # heavy import: only when actually used

        self._model = TextEmbedding(
            model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[float(x) for x in v] for v in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        (vec,) = list(self._model.query_embed(text))
        return [float(x) for x in vec]


class HashingEmbedder:
    """Deterministic feature-hashing bag-of-words embedder. Test double: no model download."""

    def __init__(self, dim: int = 256, seed: int = 0) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self._dim = dim
        self._key = seed.to_bytes(8, "big", signed=False)

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in tokenize(text):
            digest = hashlib.blake2b(tok.encode(), digest_size=8, key=self._key).digest()
            h = int.from_bytes(digest, "big")
            vec[h % self._dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


# ------------------------------------------------------------------------------- retriever


class HybridRetriever:
    """Owns one Qdrant collection plus the matching in-process BM25 index."""

    def __init__(self, client: QdrantClient, embedder: Embedder, collection: str) -> None:
        self._client = client
        self._embedder = embedder
        self._collection = collection
        self._chunks: dict[str, SopChunk] = {}
        self._order: list[str] = []
        self._bm25: BM25Okapi | None = None

    @property
    def collection(self) -> str:
        return self._collection

    def index(self, chunks: Iterable[SopChunk]) -> int:
        """(Re)build the collection and the BM25 index from ``chunks``. Returns the count."""
        items = list(chunks)
        if not items:
            raise ValueError("nothing to index")
        with _tracer.start_as_current_span("retrieval.index") as span:
            vectors = self._embedder.embed_documents([c.text for c in items])
            if self._client.collection_exists(self._collection):
                self._client.delete_collection(self._collection)
            self._client.create_collection(
                self._collection,
                vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
            )
            self._client.upsert(
                self._collection,
                points=[
                    PointStruct(
                        id=str(c.chunk_id),
                        vector=v,
                        payload=c.model_dump(mode="json"),
                    )
                    for c, v in zip(items, vectors, strict=True)
                ],
                wait=True,
            )
            self._chunks = {str(c.chunk_id): c for c in items}
            self._order = [str(c.chunk_id) for c in items]
            self._bm25 = BM25Okapi([tokenize(c.text) for c in items])
            span.set_attribute("retrieval.chunks", len(items))
        return len(items)

    def _bm25_ranking(self, query: str) -> list[str]:
        if self._bm25 is None:
            raise RuntimeError("retriever has not been indexed")
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            (i for i in range(len(self._order)) if scores[i] > 0),
            key=lambda i: (-float(scores[i]), self._order[i]),
        )
        return [self._order[i] for i in ranked]

    def _dense_ranking(self, query: str, limit: int) -> list[str]:
        result = self._client.query_points(
            self._collection,
            query=self._embedder.embed_query(query),
            limit=limit,
            with_payload=False,
        )
        return [str(p.id) for p in result.points]

    def search(self, query: RetrievalQuery) -> tuple[RetrievedChunk, ...]:
        with _tracer.start_as_current_span("retrieval.search") as span:
            span.set_attribute("retrieval.k", query.k)  # query text deliberately not recorded
            bm25 = self._bm25_ranking(query.text)
            dense = self._dense_ranking(query.text, limit=max(query.k * 4, 20))
            wanted = set(extract_identifiers(query.text.upper()))
            exact = [d for d in bm25 if wanted & set(self._chunks[d].identifiers)]

            fused = rrf_fuse([dense, bm25, exact], weights=[1.0, 1.0, EXACT_MATCH_WEIGHT])[
                : query.k
            ]
            ranks: list[Mapping[str, int]] = [
                {d: i for i, d in enumerate(lst, start=1)} for lst in (dense, bm25, exact)
            ]
            hits = tuple(
                RetrievedChunk(
                    chunk=self._chunks[doc_id],
                    rrf_score=score,
                    dense_rank=ranks[0].get(doc_id),
                    bm25_rank=ranks[1].get(doc_id),
                    exact_rank=ranks[2].get(doc_id),
                )
                for doc_id, score in fused
            )
            span.set_attribute("retrieval.hits", len(hits))
            span.set_attribute("retrieval.exact_identifiers", len(wanted))
            return hits
