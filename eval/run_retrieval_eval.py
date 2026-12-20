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
    citation_sections_by_fact,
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


def score_ranking(
    ranked_sections: list[Section], requirements: set[frozenset[Section]]
) -> tuple[int, float, float]:
    # Equivalent sections satisfy the same requirement. Chunk positions still count as ranked.
    top_sections = set(ranked_sections[:TOP_K])
    found = sum(not alternatives.isdisjoint(top_sections) for alternatives in requirements)
    relevant = set().union(*requirements)
    first_rank = next(
        (rank for rank, section in enumerate(ranked_sections, 1) if section in relevant),
        None,
    )
    return int(bool(found)), found / len(requirements), 1 / first_rank if first_rank else 0.0


def evaluate(
    name: str,
    questions: list[dict],
    chunk_sections: dict[str, Section],
    rank: Callable[[str], list[str]],
) -> tuple[float, float, float]:
    scores = []
    misses = []
    for row in questions:
        requirements = {
            frozenset(sections) for sections in citation_sections_by_fact(row).values()
        }
        ranked_sections = [chunk_sections[chunk_id] for chunk_id in rank(row["question"])]
        score = score_ranking(ranked_sections, requirements)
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

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    chunk_sections = {f"chunk-{i}": section_key(chunk) for i, chunk in enumerate(chunks)}
    dataset = load_questions(set(chunk_sections.values()))
    questions = [row for row in dataset if row["type"] == "answerable"]
    if not questions:
        parser.error("The dataset must contain answerable questions.")
    print(f"{len(questions)} answerable questions evaluated "
          f"({len(dataset) - len(questions)} refusals reserved for Tier 2).")

    def rank_bm25(question):
        return sparse_search(question, top_k=len(chunks))

    hit_rate, _, mrr = evaluate("BM25", questions, chunk_sections, rank_bm25)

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
            "Hybrid RRF", questions, chunk_sections,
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
