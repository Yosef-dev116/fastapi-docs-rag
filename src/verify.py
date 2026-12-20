"""Citation verification: independently check whether each cited chunk actually
supports the claim it's attached to, and compute a confidence score for the answer.
"""

import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent))
from generate import answer_question
from retrieval import ANSWER_TOP_K, top_dense_relevance

load_dotenv()

VERIFICATION_MODEL = "gpt-4o-mini"

VERIFY_SYSTEM_PROMPT = """You check whether a source text actually supports a claim.

Reply with exactly one word: "SUPPORTED" if the source text contains information that \
backs up the claim, or "UNSUPPORTED" if it does not (including if the source is only \
loosely related but doesn't actually confirm the specific claim being made).
"""

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def extract_claims(answer: str) -> list[dict]:
    """Split the answer into paragraphs and pair each with the citation numbers it uses.

    Paragraphs (blank-line-separated blocks) rather than sentences, deliberately: answers
    mix prose and fenced code, and naive sentence-boundary regex (splitting on '. ') breaks
    code formatting and produces meaningless fragments. A paragraph is the smallest unit
    that's still safe to split on. Paragraphs with no citation are skipped.
    """
    paragraphs = answer.split("\n\n")
    claims = []
    for paragraph in paragraphs:
        citation_numbers = [int(n) for n in CITATION_PATTERN.findall(paragraph)]
        if citation_numbers:
            claim_text = CITATION_PATTERN.sub("", paragraph).strip()
            claims.append({"claim": claim_text, "citations": citation_numbers})
    return claims


def verify_claim(claim: str, chunk_content: str, client: OpenAI) -> bool:
    response = client.chat.completions.create(
        model=VERIFICATION_MODEL,
        messages=[
            {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Source text:\n{chunk_content}\n\nClaim: {claim}"},
        ],
    )
    return response.choices[0].message.content.strip().upper().startswith("SUPPORTED")


def verify_answer(question: str, top_k: int = ANSWER_TOP_K) -> dict:
    result = answer_question(question, top_k=top_k)
    answer, chunks = result["answer"], result["chunks"]

    claims = extract_claims(answer)
    client = OpenAI()

    verifications = []
    for claim in claims:
        for citation_num in claim["citations"]:
            if citation_num < 1 or citation_num > len(chunks):
                continue
            chunk = chunks[citation_num - 1]
            supported = verify_claim(claim["claim"], chunk["content"], client)
            verifications.append(
                {
                    "claim": claim["claim"],
                    "citation": citation_num,
                    "source": chunk["source"],
                    "heading": chunk["heading"],
                    "supported": supported,
                }
            )

    total = len(verifications)
    supported_count = sum(1 for v in verifications if v["supported"])
    # None (not 0.0) when there's nothing to verify - e.g. the model declined to answer -
    # so callers can tell "no citations existed" apart from "citations existed and failed".
    citation_coverage = supported_count / total if total else None

    top_relevance = top_dense_relevance(question)
    # Simple average of the two signals the spec calls for: how relevant the best-matching
    # chunk was, and what fraction of the answer's citations actually held up under a
    # separate check. None when the model declined to answer - there's no citation claim
    # to have confidence in, only a retrieval-relevance signal, which is reported separately.
    confidence = (top_relevance + citation_coverage) / 2 if citation_coverage is not None else None

    return {
        "answer": answer,
        "chunks": chunks,
        "verifications": verifications,
        "citation_coverage": citation_coverage,
        "top_relevance": top_relevance,
        "confidence": confidence,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        print('Usage: python src/verify.py "your question here"')
        return

    question = sys.argv[1]
    result = verify_answer(question)

    print("ANSWER:")
    print(result["answer"])
    print()
    print(f"RETRIEVAL RELEVANCE (top match): {result['top_relevance']:.0%}")
    coverage = result["citation_coverage"]
    if coverage is None:
        print("CITATION VERIFICATION: no citations to check (model gave no cited claims).")
    else:
        print(f"CITATION VERIFICATION: {coverage:.0%} supported")
        print(f"CONFIDENCE SCORE: {result['confidence']:.0%}")
    for v in result["verifications"]:
        status = "OK" if v["supported"] else "FAILED"
        print(f"  [{status}] [{v['citation']}] {v['source']} - {v['heading']}")
        print(f"           claim: {v['claim']}")


if __name__ == "__main__":
    main()
