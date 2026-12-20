"""Score the application's retrievers against labeled corpus sections, offline."""

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import mean

from eval_dataset import (
    QUESTIONS_PATH,
    Section,
    labeled_sections,
    load_questions,
    section_key,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from retrieval import (
    ANSWER_TOP_K,
    CHROMA_DIR,
    CHUNKS_PATH,
    hybrid_search,
    sparse_search,
)

DEFAULT_QUERY_EMBEDDINGS = QUESTIONS_PATH.with_name("query_embeddings.json")
TOP_K = 5
# Allow a small drop from the measured BM25 baseline on the expanded set.
MIN_HIT_AT_5 = 0.56
MIN_MRR = 0.42


def retrieval_requirements(
    question: dict, chunks_by_section: dict[Section, list[tuple[str, dict]]]
) -> set[frozenset[str]]:
    by_fact: dict[str, set[str]] = {fact: set() for fact in question["expected_facts"]}
    for section in labeled_sections(question):
        candidates = chunks_by_section[section_key(section)]
        if location := section.get("retrieval_chunk"):
            candidates = [
                (chunk_id, chunk) for chunk_id, chunk in candidates
                if (chunk["chunk_index"], chunk.get("sub_index"))
                == (location["chunk_index"], location["sub_index"])
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected one chunk for {question['question']}: {section}")
        for fact in section.get("supports_facts", by_fact):
            by_fact[fact].update(chunk_id for chunk_id, _ in candidates)
    return {frozenset(ids) for ids in by_fact.values()}


def score_ranking(
    ranked_ids: list[str], requirements: set[frozenset[str]]
) -> tuple[int, float, float]:
    top_ids = set(ranked_ids[:TOP_K])
    found = sum(not alternatives.isdisjoint(top_ids) for alternatives in requirements)
    relevant = set().union(*requirements)
    first_rank = next(
        (rank for rank, chunk_id in enumerate(ranked_ids, 1) if chunk_id in relevant),
        None,
    )
    return int(bool(found)), found / len(requirements), 1 / first_rank if first_rank else 0.0


def evaluate(
    name: str,
    questions: list[dict],
    chunks: dict[str, dict],
    rank: Callable[[str], list[str]],
) -> tuple[float, float, float]:
    chunks_by_section: dict[Section, list[tuple[str, dict]]] = {}
    for chunk_id, chunk in chunks.items():
        chunks_by_section.setdefault(section_key(chunk), []).append((chunk_id, chunk))

    scores = []
    misses = []
    for row in questions:
        requirements = retrieval_requirements(row, chunks_by_section)
        score = score_ranking(rank(row["question"]), requirements)
        scores.append(score)
        if not score[0]:
            misses.append(row["question"])

    hit_rate, recall, mrr = map(mean, zip(*scores))
    print(f"{name} | Hit@5 {hit_rate:.6f} ({sum(s[0] for s in scores)}/{len(scores)})"
          f" | Recall@5 {recall:.6f} | MRR {mrr:.6f}")
    if misses:
        print(f"{name} misses at rank 5:")
        for question in misses:
            print(f"  - {question}")
    return hit_rate, recall, mrr


def load_query_embeddings(path: Path, questions: list[dict]) -> dict[str, list[float]]:
    embeddings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(embeddings, dict):
        raise ValueError("The query embedding cache must be a JSON object keyed by question.")
    for row in questions:
        question = row["question"]
        vector = embeddings.get(question)
        if not isinstance(vector, list) or not vector or not all(
            type(value) in (int, float) and math.isfinite(value) for value in vector
        ):
            raise ValueError(f"Missing or invalid cached embedding for: {question}")
    return embeddings


def rank_hybrid(question: str, embedding: list[float]) -> list[str]:
    return [
        chunk["id"]
        for chunk in hybrid_search(question, top_k=ANSWER_TOP_K, query_embedding=embedding)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-embeddings", type=Path, help="JSON mapping questions to local vectors")
    args = parser.parse_args()

    corpus = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    chunks = {f"chunk-{i}": chunk for i, chunk in enumerate(corpus)}
    dataset = load_questions({section_key(chunk) for chunk in chunks.values()})
    questions = [row for row in dataset if row["type"] == "answerable"]
    if not questions:
        parser.error("The dataset must contain answerable questions.")
    print(f"{len(questions)} answerable questions evaluated "
          f"({len(dataset) - len(questions)} refusals reserved for Tier 2).")

    def rank_bm25(question):
        return sparse_search(question, top_k=len(chunks))

    hit_rate, _, mrr = evaluate("BM25", questions, chunks, rank_bm25)

    embeddings_path = args.query_embeddings
    if embeddings_path is None and DEFAULT_QUERY_EMBEDDINGS.is_file():
        embeddings_path = DEFAULT_QUERY_EMBEDDINGS

    if embeddings_path is not None:
        if not (CHROMA_DIR / "chroma.sqlite3").is_file():
            parser.error(f"Hybrid evaluation needs the local Chroma index at {CHROMA_DIR}.")
        try:
            embeddings = load_query_embeddings(embeddings_path, questions)
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load query embeddings from {embeddings_path}: {exc}")

        evaluate(
            "Hybrid RRF", questions, chunks,
            lambda question: rank_hybrid(question, embeddings[question]),
        )
    else:
        print("Hybrid RRF skipped: no local query embedding cache. No API calls made.")

    print(f"BM25 minimums: Hit@5 {MIN_HIT_AT_5:.0%}, MRR {MIN_MRR:.0%}.")
    if hit_rate < MIN_HIT_AT_5 or mrr < MIN_MRR:
        print("BM25 retrieval regression.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
