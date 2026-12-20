"""Grounded generation: turn retrieved chunks + a question into a cited answer."""

import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import ANSWER_TOP_K, hybrid_search

load_dotenv()

GENERATION_MODEL = "gpt-4o-mini"
REFUSAL_TEMPLATE = "I don't have enough information in the docs to answer this"

SYSTEM_PROMPT = f"""You are a documentation assistant answering questions about FastAPI \
using only the numbered context blocks provided below.

Rules:
- Every factual claim in your answer must end with a citation like [1] or [2] pointing to \
the context block that supports it.
- If the answer isn't covered by the context, say "{REFUSAL_TEMPLATE}" instead of guessing.
- Prefer including relevant code from the context blocks when it directly answers the question.
"""


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{i}] Source: {chunk['source']} - Section: {chunk['heading']}\n{chunk['content']}"
        )
    return "\n\n".join(blocks)


def answer_question(question: str, top_k: int = ANSWER_TOP_K) -> dict:
    chunks = hybrid_search(question, top_k=top_k)
    context = format_context(chunks)

    client = OpenAI()
    response = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n\n{context}\n\nQuestion: {question}"},
        ],
    )

    return {"answer": response.choices[0].message.content, "chunks": chunks}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print('Usage: python src/generate.py "your question here"')
        return

    question = sys.argv[1]
    result = answer_question(question)

    print("ANSWER:")
    print(result["answer"])
    print()
    print("SOURCES:")
    for i, chunk in enumerate(result["chunks"], start=1):
        print(f"  [{i}] {chunk['source']} - {chunk['heading']}")


if __name__ == "__main__":
    main()
