# FastAPI Docs Q&A — Hybrid RAG with Citation Verification

A Retrieval-Augmented Generation system that answers questions about FastAPI
using its own tutorial documentation, with inline citations and an
independent fact-check on every cited claim.

**Live demo:** https://yosef-fastapi-docs-rag.streamlit.app

![Screenshot of the app answering "How do I add a background task in FastAPI?"](screenshot.jpg)

## Historical results

The original full-pipeline baseline used an 18-question eval set (15 answerable questions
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

## Architecture and trade-offs

Hybrid search (embeddings plus BM25, fused with reciprocal rank fusion at k=60)
instead of embeddings alone. Tutorial pages are full of exact names, and BM25
catches those. A cross-encoder reranker was cut for the weekend scope.

The committed Chroma database stays. See below.

## Why the database is in git

`data/chroma_db` is committed, including `chroma.sqlite3` and the HNSW index.
The Streamlit page does not open it on load. The first question calls
`verify_answer`, which opens the `fastapi_docs` collection in `data/chroma_db`
when dense retrieval first runs.

Streamlit Cloud runs `streamlit run src/app.py`. It does not run `src/embed.py`.
Deleting the database would make the live demo fail on the first question.
Rebuild it locally, when the corpus changes, with `python src/ingest.py` and
then `python src/embed.py`.

## Known limits

- The corpus is the FastAPI tutorial, not the whole documentation site.
- There is no reranker.

## Tech stack

Python 3.13, OpenAI (`text-embedding-3-small` + `gpt-4o-mini`), ChromaDB,
`rank_bm25`, Streamlit.

## Setup

macOS and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your `OPENAI_API_KEY`.

Tests, with no model call:

```bash
pip install pytest ruff
export OPENAI_API_KEY=not-a-real-key
pytest
ruff check src tests eval
```

## Running it

```
python src/ingest.py      # download + chunk the FastAPI tutorial docs
python src/embed.py       # embed chunks into ChromaDB
python src/generate.py "your question here"   # CLI: grounded answer
python src/verify.py "your question here"     # CLI: + citation verification + confidence
streamlit run src/app.py  # web UI
```

## Evaluation

[`eval/questions.json`](eval/questions.json) has 54 questions: the original 18,
10 exact API lookups, 10 paraphrased questions, 10 multi-part questions, and
6 additional out-of-corpus questions. Each answerable case labels the relevant
sections by source path and heading from `data/chunks.json`.

### Tier 1: Offline retrieval regression

From the repo root, after activating the virtual environment:

```bash
python -m pip install rank_bm25
python eval/run_retrieval_eval.py
```

CI runs this on every push and pull request. BM25 needs only the committed
chunks and incurs no API cost. The 45 answerable questions contribute equally.
Hit@5 is the share with at least one relevant section in the top five chunks.
Recall@5 averages the fraction of retrieval requirements covered by those chunks.
Facts with the same set of supporting sections share one requirement. Any
section in that set can satisfy it, and one section can cover multiple requirements.
When a section spans multiple chunks, a label can target the specific chunk
that contains the answer. MRR averages the reciprocal rank of the first relevant section over the
returned ranking. Refusals are scored in Tier 2.

With this scoring, BM25 reaches **0.600000 Hit@5** (27/45), **0.559259 Recall@5**,
and **0.444407 MRR**. CI requires **0.56 Hit@5** and **0.42 MRR**.

To also measure hybrid RRF, supply a local JSON object mapping each exact
answerable question to its precomputed `text-embedding-3-small` query vector
in the same embedding space as the committed Chroma index:

```bash
python -m pip install -r requirements.txt
python eval/run_retrieval_eval.py --query-embeddings /path/to/query_embeddings.json
```

The script also detects a cache at `eval/query_embeddings.json`. The hybrid
report uses the same retrieval as answer generation: six candidates from each
retriever, fused with RRF and capped at six results. Standalone BM25 still
ranks the full corpus and is the only mode subject to the CI floors.
A fresh checkout has document embeddings in Chroma but no query vectors,
so it runs BM25 alone. Tier 1 never creates embeddings or calls OpenAI.

### Tier 2: Full RAG eval on demand

Install the full dependencies and set `OPENAI_API_KEY` in the environment or
in `.env` in the repo root. This tier makes billable OpenAI calls.

```bash
python -m pip install -r requirements.txt
python eval/run_eval.py
```

In GitHub, add `OPENAI_API_KEY` as a repository Actions secret. Once the workflow
is on the default branch, run **Full RAG eval** from the Actions tab or use
`gh workflow run full-eval.yml`. See [GitHub's manual workflow guide](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).

The runner prints a table in the terminal and in the Actions job summary. It
compares correctness, faithfulness, citation accuracy, and refusal accuracy
with the [historical 18-question baseline](eval/results.json). Correctness
checks for expected facts. Faithfulness averages the share of independently
verified citations for each answerable question, with zero credit for uncited
answers. Citation accuracy counts the share of required facts stated in a claim
that cites a labeled supporting section and passes the verifier.
Refusal accuracy checks whether the whole answer matches the refusal template
after normalizing case, whitespace, and punctuation.

The historical run used page-level citation labels and omitted uncited answers
from faithfulness. Until there is a measured baseline for the expanded set, the
minimums allow drops of 20, 15, 25, and 20 percentage points, respectively, from
the historical scores. Any metric below its floor fails the run. Per-question
results go to `eval/latest_results.json` and are attached as an Actions artifact.
The historical baseline stays in `eval/results.json`.

## What was cut for a weekend scope (see [`RAG_Pipeline_Weekend_Build.md`](RAG_Pipeline_Weekend_Build.md) for the full reasoning)

Cross-encoder reranking, a 3-way chunking strategy comparison, and a separate
FastAPI API wrapper were all cut to fit a weekend. The core technical content
— hybrid retrieval with fusion, citation generation, independent citation
verification, and a real eval suite with real numbers — is what's kept and
is the actual point of the project.
