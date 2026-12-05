"""Unit tests for factorymind.retrieval.hybrid_rag (in-memory Qdrant, hashing embedder)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from factorymind.retrieval.hybrid_rag import (
    EXACT_MATCH_WEIGHT,
    RRF_K,
    HashingEmbedder,
    HybridRetriever,
    RetrievalQuery,
    SopChunk,
    extract_identifiers,
    load_sop_chunks,
    parse_sop,
    rrf_fuse,
    tokenize,
)

SOP_DIR = Path(__file__).resolve().parents[2] / "docs" / "sops"


def test_tokenizer_keeps_skus_whole_and_split() -> None:
    toks = tokenize("Order `BRG-7208-C3` now; 8,000 rpm")
    assert "brg-7208-c3" in toks
    assert {"brg", "7208", "c3"} <= set(toks)
    assert "order" in toks


def test_extract_identifiers() -> None:
    text = "Use LOTO-CNC-04, not LOTO-CNC-03; VIB-HI per SOP-CNC-004. BRG-7208-C3 x2."
    assert extract_identifiers(text) == (
        "BRG-7208-C3",
        "LOTO-CNC-03",
        "LOTO-CNC-04",
        "SOP-CNC-004",
        "VIB-HI",
    )
    assert extract_identifiers("re-seat the holder") == ()


def test_rrf_fuse_math_and_tiebreak() -> None:
    fused = dict(rrf_fuse([["a", "b"], ["b", "a"]]))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["a"] == fused["b"]
    order = [d for d, _ in rrf_fuse([["a", "b"], ["b", "a"]])]
    assert order == ["a", "b"]  # equal score + equal best rank -> id order
    with pytest.raises(ValueError, match="one weight"):
        rrf_fuse([["a"]], weights=[1.0, 2.0])


def test_exact_weight_beats_any_two_list_competitor() -> None:
    """Worst case: target missed by dense, only #2 in BM25; rival #1 in dense and BM25."""
    dense: Sequence[str] = ["rival", *[f"d{i}" for i in range(50)]]
    bm25: Sequence[str] = ["rival", "target"]
    exact: Sequence[str] = ["target"]
    fused = rrf_fuse([dense, bm25, exact], weights=[1.0, 1.0, EXACT_MATCH_WEIGHT])
    assert fused[0][0] == "target"
    # and without the weight, plain RRF would have lost
    plain = rrf_fuse([dense, bm25, exact])
    assert plain[0][0] == "rival"
    assert EXACT_MATCH_WEIGHT / (RRF_K + 1) >= 2 / (RRF_K + 1)


def test_parse_sop_sections_and_metadata(tmp_path: Path) -> None:
    raw = (
        "---\nsop_id: SOP-CNC-099\ntitle: Test SOP\nsafety_critical: true\nowner: x\n---\n"
        "# SOP-CNC-099 - Test SOP\nintro line\n\n## 1. Parts\n| a | `ABC-123` |\n\n## 2. Empty\n"
    )
    chunks = parse_sop(raw, tmp_path / "t.md")
    assert [c.section for c in chunks] == ["Overview", "1. Parts"]
    assert chunks[1].identifiers == ("ABC-123", "SOP-CNC-099")
    assert all(c.safety_critical for c in chunks)
    assert chunks == parse_sop(raw, tmp_path / "t.md")  # deterministic ids
    with pytest.raises(ValueError, match="front-matter"):
        parse_sop("# no front matter", tmp_path / "bad.md")


def test_corpus_loads_with_unique_ids() -> None:
    chunks = load_sop_chunks(SOP_DIR)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.sop_id for c in chunks} == {f"SOP-CNC-00{i}" for i in range(1, 6)}


def test_hashing_embedder_deterministic_and_normalized() -> None:
    a, b = HashingEmbedder(seed=1), HashingEmbedder(seed=1)
    v = a.embed_query("spindle bearing")
    assert v == b.embed_query("spindle bearing")
    assert sum(x * x for x in v) == pytest.approx(1.0)
    assert v != HashingEmbedder(seed=2).embed_query("spindle bearing")


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    r = HybridRetriever(QdrantClient(location=":memory:"), HashingEmbedder(seed=42), "unit_sops")
    r.index(load_sop_chunks(SOP_DIR))
    return r


@pytest.mark.parametrize(
    ("query", "sku", "sop_id"),
    [
        ("replacement spindle bearing BRG-7208-C3", "BRG-7208-C3", "SOP-CNC-004"),
        ("brg-7208-c3", "BRG-7208-C3", "SOP-CNC-004"),
        ("LOTO-CNC-04", "LOTO-CNC-04", "SOP-CNC-005"),
        ("which lockout kit is LOTO-CNC-03", "LOTO-CNC-03", "SOP-CNC-005"),
    ],
)
def test_exact_sku_ranks_first(
    retriever: HybridRetriever, query: str, sku: str, sop_id: str
) -> None:
    hits = retriever.search(RetrievalQuery(text=query, k=5))
    top = hits[0]
    assert sku in top.chunk.identifiers
    assert top.chunk.sop_id == sop_id
    assert top.exact_rank == 1
    scores = [h.rrf_score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_semantic_query_without_sku(retriever: HybridRetriever) -> None:
    hits = retriever.search(RetrievalQuery(text="coolant flow low pump", k=3))
    assert hits[0].chunk.sop_id == "SOP-CNC-003"
    assert all(h.exact_rank is None for h in hits)


def test_search_before_index_and_query_bounds() -> None:
    r = HybridRetriever(QdrantClient(location=":memory:"), HashingEmbedder(), "empty")
    with pytest.raises(RuntimeError, match="not been indexed"):
        r.search(RetrievalQuery(text="x"))
    with pytest.raises(ValueError, match="nothing to index"):
        r.index([])
    with pytest.raises(ValidationError):
        RetrievalQuery(text="x", k=0)


def test_sop_chunk_is_strict() -> None:
    with pytest.raises(ValidationError):
        SopChunk.model_validate({"sop_id": "SOP-9"})
