"""Run live generation and citation verification, then check the quality floors."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from eval_dataset import citation_sections_by_fact, load_questions, section_key

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from generate import REFUSAL_TEMPLATE
from retrieval import CHUNKS_PATH
from verify import verify_answer

BASELINE_PATH = Path(__file__).with_name("results.json")
RESULTS_PATH = Path(__file__).with_name("latest_results.json")

# Provisional absolute tolerances against the historical 18-question baseline.
# The expanded set includes more refusals and grades citations at section level.
METRICS = {
    "correctness": ("Correctness", 0.20),
    "faithfulness": ("Faithfulness", 0.15),
    "citation_accuracy": ("Citation accuracy", 0.25),
    "no_answer_accuracy": ("Refusal accuracy", 0.20),
}


def matches_fact(text: str, fact: str, question: dict) -> bool:
    patterns = question.get("expected_fact_patterns", {}).get(fact)
    if not patterns:
        return fact.casefold() in text.casefold()

    normalized = " ".join(re.sub(r"[`*]", "", text.casefold()).replace("’", "'").split())
    contradictions = question.get("contradicting_fact_patterns", {}).get(fact, ())
    if any(re.search(pattern, normalized) for pattern in contradictions):
        return False
    return any(re.search(pattern, normalized) for pattern in patterns)


def score_answerable(question: dict, result: dict) -> dict:
    facts = question["expected_facts"]
    facts_found = [fact for fact in facts if matches_fact(result["answer"], fact, question)]
    sections_by_fact = citation_sections_by_fact(question)
    supported_claims = [
        (section_key(entry), entry["claim"])
        for entry in result["verifications"]
        if entry["supported"] is True
    ]
    cited_facts = sum(
        any(section in sections_by_fact[fact] and matches_fact(claim, fact, question)
            for section, claim in supported_claims)
        for fact in facts_found
    )

    return {
        "correctness": len(facts_found) / len(facts),
        "facts_found": facts_found,
        "facts_missing": [fact for fact in facts if fact not in facts_found],
        "citation_accuracy": cited_facts / len(facts),
        "citation_coverage": result["citation_coverage"],
    }


def refusal_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold().replace("'", "").replace("’", ""))


def score_no_answer(result: dict) -> dict:
    return {"correctly_declined": refusal_words(result["answer"]) == refusal_words(REFUSAL_TEMPLATE)}


def summarize(results: list[dict]) -> dict:
    answerable = [row["score"] for row in results if row["type"] == "answerable"]
    refusals = [row["score"] for row in results if row["type"] == "no_answer"]
    return {
        "num_answerable_questions": len(answerable),
        "num_no_answer_questions": len(refusals),
        "correctness": mean(score["correctness"] for score in answerable),
        # An uncited answer gets zero credit instead of dropping out of the denominator.
        "faithfulness": mean(score["citation_coverage"] or 0.0 for score in answerable),
        "citation_accuracy": mean(score["citation_accuracy"] for score in answerable),
        "no_answer_accuracy": mean(score["correctly_declined"] for score in refusals),
    }


def compare_to_baseline(summary: dict, baseline: dict) -> tuple[str, bool]:
    heading = (
        f"Full eval: {summary['num_answerable_questions']} answerable / "
        f"{summary['num_no_answer_questions']} refusal cases. "
        f"Historical baseline: {baseline['num_answerable_questions']} answerable / "
        f"{baseline['num_no_answer_questions']} refusal cases."
    )
    lines = [
        heading,
        "",
        "| Metric | Current | Historical baseline | Delta | Minimum | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    passed = True
    for key, (name, allowed_drop) in METRICS.items():
        current = summary[key]
        historical = baseline[key]
        minimum = max(0.0, historical - allowed_drop)
        meets_minimum = current >= minimum
        passed &= meets_minimum
        status = "PASS" if meets_minimum else "FAIL"
        lines.append(
            f"| {name} | {current:.2%} | {historical:.2%} | "
            f"{(current - historical) * 100:+.2f} pp | {minimum:.2%} | {status} |"
        )
    return "\n".join(lines), passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS_PATH, help="Write this run's JSON here")
    args = parser.parse_args()
    if args.output.resolve() == BASELINE_PATH.resolve():
        parser.error("The output path must differ from the historical baseline.")

    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY in the environment or .env before running the full eval.")

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["summary"]
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    questions = load_questions({section_key(chunk) for chunk in chunks})
    if {row["type"] for row in questions} != {"answerable", "no_answer"}:
        parser.error("The full eval needs both answerable and refusal questions.")

    results = []
    for i, row in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {row['question']}", flush=True)
        result = verify_answer(row["question"])
        score = (score_answerable(row, result) if row["type"] == "answerable"
                 else score_no_answer(result))
        results.append({
            "question": row["question"],
            "type": row["type"],
            "answer": result["answer"],
            "score": score,
            "verifications": result["verifications"],
        })

    summary = summarize(results)
    table, passed = compare_to_baseline(summary, baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n{table}\n\nPer-question results saved to {args.output}")
    if summary_file := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(summary_file).open("a", encoding="utf-8") as report:
            report.write(table + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
