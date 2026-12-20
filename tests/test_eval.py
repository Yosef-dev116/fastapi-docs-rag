import json

import pytest

import retrieval
from eval_dataset import QUESTIONS_PATH
from generate import REFUSAL_TEMPLATE
from run_eval import METRICS, compare_to_baseline, score_answerable, score_no_answer
from run_retrieval_eval import evaluate, load_query_embeddings, rank_hybrid, score_ranking


def test_retrieval_scores_distinct_sections_within_five_chunk_slots():
    first = "chunk-0"
    second = "chunk-1"
    ranking = [first] * 5 + [second]

    first_only = frozenset({first})
    second_only = frozenset({second})
    assert score_ranking(ranking, {first_only, second_only}) == (1, 0.5, 1.0)
    assert score_ranking(ranking, {second_only}) == (0, 0.0, 1 / 6)


def test_hybrid_benchmark_excludes_a_chunk_ranked_seventh_in_both_lists(monkeypatch):
    shared_seventh = "chunk-12"
    dense = [f"chunk-{i}" for i in range(6)] + [shared_seventh]
    sparse = [f"chunk-{i}" for i in range(6, 12)] + [shared_seventh]
    vector = [0.2, 0.4]
    monkeypatch.setattr(retrieval, "_chunks", [{}] * 13)

    def fake_dense(query_embedding, top_k):
        assert query_embedding == vector
        assert top_k == 6
        return dense[:top_k]

    def fake_sparse(query, top_k):
        assert query == "cached question"
        assert top_k == 6
        return sparse[:top_k]

    def unexpected_live_search(*args, **kwargs):
        pytest.fail("The benchmark must use the cached query vector.")

    monkeypatch.setattr(retrieval, "dense_search_by_embedding", fake_dense)
    monkeypatch.setattr(retrieval, "sparse_search", fake_sparse)
    monkeypatch.setattr(retrieval, "dense_search", unexpected_live_search)

    assert retrieval.reciprocal_rank_fusion([dense, sparse])[0] == shared_seventh
    ranked = rank_hybrid("cached question", vector)
    assert shared_seventh not in ranked
    assert ranked == [chunk for pair in zip(dense[:3], sparse[:3]) for chunk in pair]


def test_query_embedding_cache_requires_an_object(tmp_path):
    cache = tmp_path / "query_embeddings.json"
    cache.write_text("[]")
    with pytest.raises(ValueError, match="JSON object keyed by question"):
        load_query_embeddings(cache, [{"question": "q"}])


@pytest.fixture(scope="module")
def questions():
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("start", "heading", "recall"), [
    ("How do I add extra validation", "Add `Query` to `Annotated` in the `q` parameter", 1.0),
    ("How can I prevent a partial PATCH", "Partial updates with `PATCH`", 1.0),
    ("How can I prevent a partial PATCH", "Using the `jsonable_encoder`", 0.5),
])
def test_retrieval_credits_equivalent_sections(questions, start, heading, recall):
    question = next(row for row in questions if row["question"].startswith(start))
    sections = question["expected_sections"] + question.get("additional_citation_sections", [])
    chunks = {f"chunk-{i}": section for i, section in enumerate(sections)}
    relevant_id = next(chunk_id for chunk_id, section in chunks.items()
                       if section["heading"] == heading)
    assert evaluate("Test", [question], chunks, lambda _: [relevant_id]) == (1.0, recall, 1.0)


@pytest.mark.parametrize(("start", "heading", "credit"), [
    ("How do I add extra validation", "Add `Query` to `Annotated` in the `q` parameter", 1.0),
    ("How can I prevent a partial PATCH", "Partial updates with `PATCH`", 1.0),
    ("How can I prevent a partial PATCH", "Using the `jsonable_encoder`", 1 / 3),
])
def test_citation_credit_for_sufficient_sections(questions, start, heading, credit):
    question = next(row for row in questions if row["question"].startswith(start))
    candidates = question["expected_sections"] + question.get("additional_citation_sections", [])
    relevant = next(section for section in candidates if section["heading"] == heading)
    claim = " ".join(question["expected_facts"])
    verification = relevant | {"claim": claim, "supported": True}
    same_page_wrong_heading = verification | {"heading": "Introduction"}
    answer = {
        "answer": claim,
        "citation_coverage": 1.0,
        "verifications": [same_page_wrong_heading, verification, verification],
    }

    assert score_answerable(question, answer)["citation_accuracy"] == pytest.approx(credit)
    answer["verifications"] = [same_page_wrong_heading]
    assert score_answerable(question, answer)["citation_accuracy"] == 0


def test_citation_credit_requires_verifier_support_for_the_fact(questions):
    question = next(row for row in questions if row["question"].startswith("How can I prevent a partial PATCH"))
    patch_section = question["expected_sections"][0]
    update_claim = "Use model_dump(exclude_unset=True) and model_copy to apply the changes."
    encoding_claim = "Use jsonable_encoder to produce JSON-compatible data."
    answer = {
        "answer": f"{update_claim} [1]\n\n{encoding_claim} [1]",
        "citation_coverage": 0.5,
        "verifications": [
            patch_section | {"claim": update_claim, "supported": True},
            patch_section | {"claim": encoding_claim, "supported": False},
        ],
    }

    assert score_answerable(question, answer)["citation_accuracy"] == pytest.approx(2 / 3)
    answer["verifications"] = answer["verifications"][1:]
    assert score_answerable(question, answer)["citation_accuracy"] == 0


@pytest.mark.parametrize(("answer", "correct"), [
    ("  I don’t have enough information in the docs\n to answer this.  ", True),
    (f"_{REFUSAL_TEMPLATE}._", True),
    (REFUSAL_TEMPLATE + ". Try deploying it with Helm.", False),
    (REFUSAL_TEMPLATE + " [1]", False),
])
def test_refusal_requires_the_complete_template_and_no_other_content(answer, correct):
    assert score_no_answer({"answer": answer})["correctly_declined"] is correct


@pytest.mark.parametrize(("answer", "correctness"), [
    ("`raw_data` sends data without JSON encoding. `data` and `raw_data` are mutually exclusive.", 1.0),
    ("With **raw_data**, the payload goes out verbatim. Supply exactly one of "
     "`data` or `raw_data` per event.", 1.0),
    ("`raw_data` does not bypass JSON encoding, and `data` and `raw_data` are not mutually exclusive.", 0.0),
    ("`raw_data` is JSON-encoded. You can use both `data` and `raw_data` on one event.", 0.0),
    ("The raw_data payload is passed straight through, without serializing it to JSON. "
     "Only one of data or raw_data may be supplied on an event.", 1.0),
    ("There is no JSON serialization when you supply raw_data. "
     "Set one parameter per event: data or raw_data.", 1.0),
    ("The statement 'raw_data bypasses JSON encoding' is false. "
     "It is false that data and raw_data are mutually exclusive.", 0.0),
    ("Do not use raw_data to bypass JSON encoding. You can't use only one of data or raw_data.", 0.0),
    ("`raw_data` bypasses JSON encoding. You can use both `data` and `raw_data`.", 0.5),
    ("`raw_data` is JSON-encoded. You cannot set both `data` and `raw_data`.", 0.5),
])
def test_sse_answer_must_express_both_facts(questions, answer, correctness):
    question = next(row for row in questions if row["question"].startswith("What does ServerSentEvent"))
    result = {"answer": answer, "citation_coverage": None, "verifications": []}
    assert score_answerable(question, result)["correctness"] == correctness


@pytest.mark.parametrize(("answer", "correctness"), [
    ("Use `Path(ge=1)`.", 1.0),
    ("Use `Path(gt=0)` for an integer ID.", 1.0),
    ("Require the ID to be at least 1.", 1.0),
    ("Use Path(gt=1) to require an integer ID strictly greater than 1", 0.0),
    ("Use `Path(ge=10)`.", 0.0),
    ("Do not use Path(ge=1); use Path(gt=1) instead.", 0.0),
    ("Use Path(gt=1) for the ID and set limit >= 1.", 0.0),
    ("Use Path(ge=1) for item_id. Path(gt=1) would exclude 1.", 1.0),
    ("Do not use Path(gt=1) because it excludes 1. Use Path(ge=1).", 1.0),
])
def test_path_answer_requires_an_inclusive_boundary_of_one(questions, answer, correctness):
    question = next(row for row in questions if row["question"].startswith("How do I use Path(ge=1)"))
    result = {"answer": answer, "citation_coverage": None, "verifications": []}
    assert score_answerable(question, result)["correctness"] == correctness


@pytest.mark.parametrize(("answer", "correctness"), [
    ("It hides the query parameter from the generated OpenAPI schema.", 1.0),
    ("Set include_in_schema=False to make this query parameter appear in OpenAPI.", 0.0),
])
def test_schema_exclusion_answer_requires_omitting_the_parameter(questions, answer, correctness):
    question = next(row for row in questions if row["question"].startswith("What does Query(include_in_schema"))
    result = {"answer": answer, "citation_coverage": None, "verifications": []}
    assert score_answerable(question, result)["correctness"] == correctness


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


def test_redirect_union_retrieval_requires_the_answer_bearing_chunk(questions):
    question = next(row for row in questions if "either a redirect or a dictionary" in row["question"])
    chunks = json.loads((QUESTIONS_PATH.parent.parent / "data/chunks.json").read_text(encoding="utf-8"))
    ranking = ["chunk-0", "chunk-1", "chunk-286", "chunk-2", "chunk-3", "chunk-4", "chunk-287"]
    chunks_by_id = {f"chunk-{i}": chunk for i, chunk in enumerate(chunks)}
    assert evaluate("Test", [question], chunks_by_id, lambda _: ranking) == (0, 0, 1 / 7)


@pytest.mark.parametrize(("question_prefix", "answer", "expected"), [
    ("What does ServerSentEvent", "It is incorrect to say that raw_data bypasses JSON encoding. "
     "data and raw_data are mutually exclusive.", 0.5),
    ("What does ServerSentEvent", "raw_data sends a pre-serialized string directly. "
     "Provide data or raw_data, never both.", 1.0),
    ("What is the request and response order",
     "The first added middleware runs first on requests and last on responses. "
     "Set response.headers['X-Process-Time'] before returning.", 1 / 3),
    ("How do I use Path(ge=1)",
     "To enforce an inclusive lower bound of 1 for the ID, use Path(gt=1).", 0.0),
], ids=["sse-denial", "sse-paraphrase", "middleware-reversed", "path-wrong-recommendation"])
def test_rereview_answer_regressions(questions, question_prefix, answer, expected):
    question = next(row for row in questions if row["question"].startswith(question_prefix))
    result = {"answer": answer, "citation_coverage": None, "verifications": []}
    assert score_answerable(question, result)["correctness"] == expected


@pytest.mark.parametrize(("answer", "expected"), [
    ("The last-added middleware runs first on requests and last on responses. "
     "Set response.headers['X-Process-Time'] before returning.", 1.0),
    ("The last added middleware runs first on requests and first on responses. "
     "Set response.headers['X-Process-Time'] before returning.", 2 / 3),
])
def test_middleware_order_checks_each_direction(questions, answer, expected):
    question = next(row for row in questions if row["question"].startswith("What is the request and response order"))
    result = {"answer": answer, "citation_coverage": None, "verifications": []}
    assert score_answerable(question, result)["correctness"] == expected
