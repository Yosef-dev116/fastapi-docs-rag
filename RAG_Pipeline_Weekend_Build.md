# RAG Pipeline with Hybrid Search — Weekend Build

Scoped down from the 12-14 day "BASWE" version to an actual weekend
(~16-18 hours across Sat/Sun). Cuts are marked explicitly so you know what
was skipped and can add it back later if you want to extend the project.

## What You're Building

A Retrieval-Augmented Generation system that ingests a real set of documents,
retrieves relevant context using **both** dense (embedding) and sparse
(keyword/BM25) search, and generates answers with inline citations —
plus a small hand-built eval set that gives you real accuracy numbers to
put in your README and say out loud in an interview.

## Pick Your Corpus First (do this before anything else)

Use **real content**, not a toy single PDF. Good weekend-sized options:

- Public docs for a well-known tool (FastAPI, Stripe API, Pydantic) — instantly
  recognizable to any interviewer, no context needed to explain it.
- Your own UPEI course material (syllabi + lecture notes) — more personal,
  but you'll need to explain the domain in the interview.

**Recommendation: pick a public API/framework's docs.** ~30-80 pages of
markdown/HTML is plenty. Recognizability beats personal relevance here.

## What Was Cut From the Full 15-Project Version (and why)

| Cut | Why it's safe to cut for a weekend |
|---|---|
| 3-way chunking strategy comparison | Pick one strategy (structure-aware) and move on — the comparison data is a nice-to-have, not the core skill being demonstrated |
| Cross-encoder reranker pass | Real improvement, but a second scoring pass adds a day of tuning for marginal precision gain at this scale |
| 50+ question eval set | 15-20 hand-written Q&A pairs is still a real, defensible eval — just smaller |
| Prometheus/Grafana | Total overkill for a single-user weekend project; a printed summary table does the same job |
| Full docker-compose multi-service | One Dockerfile for the app is enough; you don't have multiple services to orchestrate |
| Separate FastAPI microservice layer | Streamlit can call the pipeline directly; add a FastAPI wrapper later if you want an "API" bullet point |

**Kept, because it's the actual point of this project:** hybrid (dense + sparse)
retrieval with fusion, citation generation, citation *verification*, and a
real (if small) eval suite with real numbers.

## Tech Stack

| Component | Tool | Notes |
|---|---|---|
| Language | Python 3.11+ | |
| Embeddings | OpenAI `text-embedding-3-small` | Cheap, fast |
| Vector store | ChromaDB (file-based) | No server to run |
| Sparse search | `rank_bm25` | Pure Python, ~20 lines to wire up |
| LLM | GPT-4o or Claude Sonnet | Grounded generation + citation |
| UI | Streamlit | Fastest way to a working demo UI |
| Containerization | Single Dockerfile | Optional if time allows Sunday evening |

---

## Day 1 (Saturday) — Ingestion + Retrieval

**Morning (2-3h): Ingestion & chunking**
1. Load your chosen docs (markdown/text/HTML — `BeautifulSoup` for HTML, plain
   read for markdown).
2. Chunk by section headers (structure-aware — split on `#`/`##` in markdown,
   or `<h1>`/`<h2>` in HTML). Keep chunk metadata: source file, section
   heading, chunk index.
3. Embed every chunk with `text-embedding-3-small`, store in ChromaDB with
   the metadata attached.

**Afternoon (3-4h): Hybrid retrieval**
1. Dense retrieval: query ChromaDB, top-k=10 by cosine similarity.
2. Sparse retrieval: build a BM25 index over the same chunks with
   `rank_bm25`, top-k=10 by BM25 score.
3. Fusion: implement Reciprocal Rank Fusion (RRF) to merge the two ranked
   lists into one. This is the "hybrid" part — a few dozen lines of code,
   real algorithmic content for an interview.
4. Sanity-check with 5-10 manual queries against your corpus. Does the top
   result actually look relevant?

**Evening (1-2h): Grounded generation**
1. Build the prompt: numbered context blocks + instruction to cite sources
   as `[1]`, `[2]`, etc., and to say "I don't have enough information" rather
   than guess.
2. Wire it up end to end: question → hybrid retrieve → generate → print
   answer with citations.

**Talking point for later:** be ready to explain *why* hybrid beats
dense-only for technical docs — exact keyword matches (function names, error
codes, config keys) are exactly what embeddings are weakest at and BM25 is
strongest at.

---

## Day 2 (Sunday) — Verification, Eval, UI, Polish

**Morning (2-3h): Citation verification + confidence**
1. After generation, parse out the citations and re-check each one: does
   chunk `[1]` actually support the claim it's attached to? Use a second,
   cheap LLM call per citation (or batch them in one call) to verify.
2. Compute a simple confidence score: retrieval relevance (top result's
   similarity score) + citation coverage (% of claims with a verified
   citation).
3. Handle the no-answer case: if retrieval confidence is low, return "I
   couldn't find this in the docs" instead of a guess.

**Midday (2-3h): Build the eval set and run it**
1. Write 15-20 question/answer pairs by hand, tied to specific sections of
   your corpus. Include a couple of "no answer in the corpus" questions —
   these test that your system doesn't hallucinate.
2. Score each: correctness (does the answer match?), faithfulness (are
   claims grounded in retrieved context?), citation accuracy.
3. This gives you the real number for your README: *"X% correctness, Y%
   citation accuracy across a 15-20 question eval set."*

**Afternoon (2h): Streamlit UI**
1. Text input for the question.
2. Display: generated answer with citations, the retrieved chunks below it
   (so a reviewer can see what fed the answer), and the confidence score.

**Evening (1-2h): Polish**
1. README: what it does, the eval numbers up top, architecture in one
   paragraph, setup instructions.
2. Screenshot or short screen recording of a real question being answered.
3. Push to GitHub. Optional: single Dockerfile if you have time left.

---

## Interview Talking Points (have these ready)

- **Why hybrid, not just dense embeddings?** Technical docs have exact terms
  (function names, error codes) that semantic search alone often misses.
- **What did citation verification catch?** Have a real example from your
  own eval run where a citation looked plausible but didn't actually support
  the claim — this is a genuinely interesting failure mode to describe.
- **What would you add with more time?** Cross-encoder reranking, the 3-way
  chunking comparison, a proper FastAPI layer. Knowing what you *cut and why*
  is itself a signal of engineering judgment, not a weakness to hide.

## On Using AI to Build This

Build this with Claude Code's help — that's normal. The bar for "I built
this" is: you understand every architectural decision (why RRF, why this
chunk size, why verify citations separately from generation) well enough to
explain and defend it live, and you could modify or debug it without help if
something broke. Walk through the reasoning as you go, don't just accept
generated code — that's what actually makes it yours.
