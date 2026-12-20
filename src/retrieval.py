"""Hybrid retrieval: dense (embedding) search + sparse (BM25) search, fused with RRF."""

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

DATA_DIR = Path(__file__).parent.parent / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "fastapi_docs"
EMBEDDING_MODEL = "text-embedding-3-small"
ANSWER_TOP_K = 6

_openai = None
_chunks: list[dict] | None = None
_collection = None
_bm25: BM25Okapi | None = None


def _ensure_loaded():
    """Load chunks and the BM25 index without initializing dense retrieval."""
    global _chunks, _bm25
    if _chunks is not None:
        return

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    _bm25 = BM25Okapi([c["content"].lower().split() for c in chunks])
    _chunks = chunks


def _get_collection():
    global _collection
    if _collection is None:
        import chromadb
        from chromadb.config import Settings

        chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
        )
        _collection = chroma_client.get_collection(COLLECTION_NAME, embedding_function=None)
    return _collection


def _embed_query(query: str) -> list[float]:
    global _openai
    if _openai is None:
        from dotenv import load_dotenv
        from openai import OpenAI

        load_dotenv()
        _openai = OpenAI()

    response = _openai.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    return response.data[0].embedding


def dense_search_by_embedding(embedding: list[float], top_k: int = 10) -> list[str]:
    """Rank chunk IDs with a supplied vector, without embedding the query."""
    results = _get_collection().query(query_embeddings=[embedding], n_results=top_k)
    return results["ids"][0]


def dense_search(query: str, top_k: int = 10) -> list[str]:
    """Chunk ids ranked by cosine similarity between query and chunk embeddings."""
    return dense_search_by_embedding(_embed_query(query), top_k=top_k)


def sparse_search(query: str, top_k: int = 10) -> list[str]:
    """Chunk ids ranked by BM25 keyword overlap score."""
    _ensure_loaded()
    tokenized_query = query.lower().split()
    scores = _bm25.get_scores(tokenized_query)
    ranked_positions = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [f"chunk-{i}" for i in ranked_positions]


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    """Merge ranked id lists into one ranking: score(id) = sum of 1/(k + rank) across lists.

    Items ranked highly in either list score well; items appearing in both score best.
    k=60 is the standard RRF constant from the original paper - it dampens the difference
    between rank 1 and rank 2 so one list's top pick doesn't completely dominate.
    """
    scores: dict[str, float] = {}
    for ranked_list in ranked_lists:
        for rank, chunk_id in enumerate(ranked_list):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda cid: scores[cid], reverse=True)


def top_dense_relevance(query: str) -> float:
    """Cosine similarity (0-1) of the single closest chunk to the query.

    Collection is configured with hnsw:space=cosine, so Chroma's returned "distance" is
    cosine distance (0=identical, 2=opposite); similarity = 1 - distance.
    """
    query_embedding = _embed_query(query)
    results = _get_collection().query(query_embeddings=[query_embedding], n_results=1)
    distance = results["distances"][0][0]
    return 1.0 - distance


def hybrid_search(
    query: str, top_k: int = 10, *, query_embedding: list[float] | None = None
) -> list[dict]:
    """Fuse dense and sparse candidates, using a cached vector when supplied."""
    _ensure_loaded()
    if query_embedding is None:
        dense_ids = dense_search(query, top_k=top_k)
    else:
        dense_ids = dense_search_by_embedding(query_embedding, top_k=top_k)
    sparse_ids = sparse_search(query, top_k=top_k)
    fused_ids = reciprocal_rank_fusion([dense_ids, sparse_ids])[:top_k]

    results = []
    for chunk_id in fused_ids:
        position = int(chunk_id.split("-")[1])
        results.append({"id": chunk_id, **_chunks[position]})
    return results
