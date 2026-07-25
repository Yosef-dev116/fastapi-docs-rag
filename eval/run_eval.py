"""Run the hand-written eval set against the full pipeline and score it.

Scores three things, matching the spec:
- correctness: does the answer contain the key facts we expect? (answerable questions)
- faithfulness: what fraction of cited claims passed independent verification?
- citation accuracy: was the doc section we expect actually cited?
Plus a fourth check specific to this project: does the system correctly decline
to answer the deliberately out-of-corpus questions, instead of hallucinating?
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from verify import verify_answer

QUESTIONS_PATH = Path(__file__).parent / "questions.json"
RESULTS_PATH = Path(__file__).parent / "results.json"

DECLINE_PHRASE = "i don't have enough information"


def score_answerable(question: dict, result: dict) -> dict:
    answer_lower = result["answer"].lower()
    facts = question["expected_facts"]
    facts_found = [f for f in facts if f.lower() in answer_lower]
    correctness = len(facts_found) / len(facts) if facts else 1.0

    cited_sources = {v["source"] for v in result["verifications"]}
    citation_accuracy = 1.0 if question["expected_source"] in cited_sources else 0.0

    return {
        "correctness": correctness,
        "facts_found": facts_found,
        "facts_missing": [f for f in facts if f not in facts_found],
        "citation_accuracy": citation_accuracy,
        "citation_coverage": result["citation_coverage"],
    }


def score_no_answer(result: dict) -> dict:
    declined = DECLINE_PHRASE in result["answer"].lower()
    return {"correctly_declined": declined}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    per_question_results = []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] {q['question']}")
        result = verify_answer(q["question"])

        if q["type"] == "answerable":
            score = score_answerable(q, result)
        else:
            score = score_no_answer(result)

        per_question_results.append(
            {
                "question": q["question"],
                "type": q["type"],
                "answer": result["answer"],
                "score": score,
                "verifications": result["verifications"],
            }
        )

    answerable_results = [r for r in per_question_results if r["type"] == "answerable"]
    no_answer_results = [r for r in per_question_results if r["type"] == "no_answer"]

    avg_correctness = sum(r["score"]["correctness"] for r in answerable_results) / len(
        answerable_results
    )
    avg_citation_accuracy = sum(
        r["score"]["citation_accuracy"] for r in answerable_results
    ) / len(answerable_results)
    coverages = [
        r["score"]["citation_coverage"]
        for r in answerable_results
        if r["score"]["citation_coverage"] is not None
    ]
    avg_faithfulness = sum(coverages) / len(coverages) if coverages else 0.0
    no_answer_accuracy = (
        sum(1 for r in no_answer_results if r["score"]["correctly_declined"])
        / len(no_answer_results)
        if no_answer_results
        else 0.0
    )

    summary = {
        "num_answerable_questions": len(answerable_results),
        "num_no_answer_questions": len(no_answer_results),
        "correctness": avg_correctness,
        "faithfulness": avg_faithfulness,
        "citation_accuracy": avg_citation_accuracy,
        "no_answer_accuracy": no_answer_accuracy,
    }

    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": per_question_results}, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 60)
    print(f"EVAL RESULTS ({len(questions)} questions: "
          f"{len(answerable_results)} answerable, {len(no_answer_results)} out-of-corpus)")
    print("=" * 60)
    print(f"Correctness:        {avg_correctness:.0%}  (expected facts present in answer)")
    print(f"Faithfulness:       {avg_faithfulness:.0%}  (cited claims that passed verification)")
    print(f"Citation accuracy:  {avg_citation_accuracy:.0%}  (correct doc section actually cited)")
    print(f"No-answer accuracy: {no_answer_accuracy:.0%}  (correctly declined out-of-corpus questions)")
    print()
    print(f"Full results saved to {RESULTS_PATH}")

    print()
    print("Questions with issues:")
    for r in answerable_results:
        if r["score"]["correctness"] < 1.0 or r["score"]["citation_accuracy"] < 1.0:
            print(f"  - {r['question']}")
            print(f"      missing facts: {r['score']['facts_missing']}")
            print(f"      citation_accuracy: {r['score']['citation_accuracy']}")
    for r in no_answer_results:
        if not r["score"]["correctly_declined"]:
            print(f"  - (should have declined) {r['question']}")
            print(f"      answer given: {r['answer'][:150]}")


if __name__ == "__main__":
    main()
