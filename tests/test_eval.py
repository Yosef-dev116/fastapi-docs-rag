import pytest

from run_eval import METRICS, compare_to_baseline, score_answerable
from run_retrieval_eval import score_ranking


def test_retrieval_scores_distinct_sections_within_five_chunk_slots():
    first = ("tutorial/a.md", "Setup")
    second = ("tutorial/b.md", "Setup")
    ranking = [first] * 5 + [second]

    assert score_ranking(ranking, {first, second}) == (1, 0.5, 1.0)
    assert score_ranking(ranking, {second}) == (0, 0.0, 1 / 6)


def test_citation_scoring_requires_the_expected_sections():
    first = {"source": "tutorial.md", "heading": "First"}
    second = {"source": "tutorial.md", "heading": "Second"}
    unrelated = {"source": "tutorial.md", "heading": "Introduction"}
    question = {"expected_facts": ["value"], "expected_sections": [first, second]}
    answer = {"answer": "value [1]", "citation_coverage": 1.0,
              "verifications": [unrelated, first, first]}

    assert score_answerable(question, answer)["citation_accuracy"] == 0.5


@pytest.mark.parametrize("metric", METRICS)
def test_any_metric_below_its_floor_fails(metric):
    baseline = {
        "num_answerable_questions": 15,
        "num_no_answer_questions": 3,
        **dict.fromkeys(METRICS, 1.0),
    }
    summary = baseline | {metric: 1.0 - METRICS[metric][1]}
    assert compare_to_baseline(summary, baseline)[1]

    summary[metric] -= 0.01
    table, passed = compare_to_baseline(summary, baseline)
    assert not passed
    assert table.count("| FAIL |") == 1
