"""Citation parsing only. The verifier model is not called."""

from verify import extract_claims


def test_pairs_a_paragraph_with_its_citation_numbers():
    answer = (
        "FastAPI uses type hints for request data. [1]\n\n"
        "```\npath: /items/{item_id}. [2]\n```\n\n"
        "This paragraph cites nothing."
    )

    claims = extract_claims(answer)

    assert len(claims) == 2
    assert claims[0]["citations"] == [1]
    assert "[1]" not in claims[0]["claim"]
    assert "type hints" in claims[0]["claim"]
    assert claims[1]["citations"] == [2]


def test_skips_paragraphs_with_no_citation():
    assert extract_claims("Just prose.\n\nStill none.") == []


def test_collects_every_citation_in_the_paragraph():
    claims = extract_claims("Both sources agree on the parameter name. [1] [3]")
    assert claims == [
        {
            "claim": "Both sources agree on the parameter name.",
            "citations": [1, 3],
        }
    ]
