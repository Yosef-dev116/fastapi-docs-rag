# FastAPI Docs Q&A — Hybrid RAG with Citation Verification

A Retrieval-Augmented Generation system that answers questions about FastAPI
using its own tutorial documentation, with inline citations and an
independent fact-check on every cited claim.

![Screenshot of the app answering "How do I add a background task in FastAPI?"](screenshot.jpg)

## Results

Scored against a hand-written, 18-question eval set (15 answerable questions
spanning path/query params, request bodies, error handling, security/JWT,
cookies, headers, CORS, testing, SQL databases, file uploads, and middleware;
3 deliberately out-of-corpus questions to test honest refusal):

| Metric | Score |
|---|---|
| Correctness (expected facts present in the answer) | **100%** |
| Faithfulness (cited claims that passed independent verification) | **86%** |
| Citation accuracy (correct doc section actually cited) | **100%** |
| No-answer accuracy (correctly declined out-of-corpus questions) | **100%** |

Full per-question results in [`eval/results.json`](eval/results.json).

## What it does

1. **Retrieves** relevant documentation using **hybrid search**: dense
   (OpenAI embeddings + ChromaDB, for semantic similarity) and sparse
   (BM25, for exact keyword/term matches), merged with Reciprocal Rank
   Fusion.
2. **Generates** an answer using only the retrieved context, with every
   claim cited as `[1]`, `[2]`, etc. — or an honest "I don't have enough
   information" if the docs don't cover the question.
3. **Verifies** each citation with a second, independent LLM call that
   checks whether the cited chunk actually supports the specific claim
   attached to it — catching citations that are topically plausible but
   don't actually back up what's being claimed.
4. **Scores confidence** as a combination of retrieval relevance and
   citation coverage.

All of this is exposed through a Streamlit UI where you can ask a question
and see the answer, the confidence breakdown, the citation verification
detail, and the raw retrieved chunks behind the answer.

## Why hybrid search, not just embeddings?

Technical documentation is full of exact terms — function names
(`BackgroundTasks`), error codes, config keys — that semantic embedding
search can sometimes miss, because "meaning" isn't really what a function
name is about. BM25 keyword search catches those; embeddings catch
paraphrased/conceptual questions embeddings alone would miss. Combining both
with Reciprocal Rank Fusion gets the benefit of each.

## A real failure mode citation verification caught

For the question *"How do I declare a request body using a Pydantic model?"*,
the model cited both a general introductory section and a more specific
section (about combining a path parameter with a request body) for a claim
specifically about that combination. Verification correctly flagged the
general section as not actually supporting that specific compound claim,
while confirming the specific section did. It's a good example of the
verification step doing real work rather than rubber-stamping the first
model's citations.

## Tech stack

Python 3.13, OpenAI (`text-embedding-3-small` + `gpt-4o-mini`), ChromaDB,
`rank_bm25`, Streamlit.

## Setup

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`.

## Running it

```
python src/ingest.py      # download + chunk the FastAPI tutorial docs
python src/embed.py       # embed chunks into ChromaDB
python src/generate.py "your question here"   # CLI: grounded answer
python src/verify.py "your question here"     # CLI: + citation verification + confidence
python eval/run_eval.py   # run the full eval set
streamlit run src/app.py  # web UI
```

## What was cut for a weekend scope (see [`RAG_Pipeline_Weekend_Build.md`](RAG_Pipeline_Weekend_Build.md) for the full reasoning)

Cross-encoder reranking, a 3-way chunking strategy comparison, and a separate
FastAPI API wrapper were all cut to fit a weekend. The core technical content
— hybrid retrieval with fusion, citation generation, independent citation
verification, and a real eval suite with real numbers — is what's kept and
is the actual point of the project.
