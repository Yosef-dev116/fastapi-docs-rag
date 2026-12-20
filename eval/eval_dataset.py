"""Shared question-set loading and corpus section labels."""

import json
from pathlib import Path

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
Section = tuple[str, str]


def section_key(entry: dict) -> Section:
    return entry["source"], entry["heading"]


def labeled_sections(question: dict) -> list[dict]:
    return [*question["expected_sections"], *question.get("additional_citation_sections", [])]


def citation_sections_by_fact(question: dict) -> dict[str, set[Section]]:
    sections_by_fact = {fact: set() for fact in question["expected_facts"]}
    for section in labeled_sections(question):
        for fact in section.get("supports_facts", question["expected_facts"]):
            sections_by_fact[fact].add(section_key(section))
    return sections_by_fact


def load_questions(chunk_sections: set[Section]) -> list[dict]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    seen = set()
    for row in questions:
        question = row["question"]
        if question in seen:
            raise ValueError(f"Duplicate question: {question}")
        seen.add(question)
        if row["type"] == "answerable":
            if not row["expected_facts"]:
                raise ValueError(f"Missing expected facts for: {question}")
            sections = [section_key(entry) for entry in row["expected_sections"]]
            if not sections or len(sections) != len(set(sections)):
                raise ValueError(f"Expected unique, nonempty source sections for: {question}")
            sections_by_fact = citation_sections_by_fact(row)
            if not all(sections_by_fact.values()):
                raise ValueError(f"Missing citation support for one or more facts: {question}")
            citation_sections = set().union(*sections_by_fact.values())
            unknown = (set(sections) | citation_sections) - chunk_sections
            if unknown:
                raise ValueError(f"Unknown source section(s) for {question}: {sorted(unknown)}")
        elif row["type"] != "no_answer":
            raise ValueError(f"Unknown question type: {row['type']}")
    return questions
