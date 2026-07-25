# Progress Log — RAG Pipeline with Hybrid Search

## Status: Day 2 nearly complete (verification, eval set, and UI all done - README/polish left)

## Setup
- [x] Project folder structure created (`src/`, `data/`, `eval/`)
- [x] `requirements.txt`, `.env.example`, `.gitignore` added
- [x] `DEV_GUIDE.md` written
- [x] Corpus chosen: FastAPI tutorial docs (`docs/en/docs/tutorial/` from the fastapi/fastapi repo, 51 files)
- [x] Virtual environment created + dependencies installed
- [x] API keys added to `.env`

## Day 1 — Ingestion + Retrieval
- [x] Load and chunk corpus (structure-aware, by headers) — `src/ingest.py`, 408 chunks in `data/chunks.json`
  - Inlined FastAPI docs' `{* docs_src/x/y.py *}` code-snippet placeholders into real code blocks (181/348 chunks originally had unresolved placeholders — fixed by resolving to `docs_src/` at repo root)
  - Cleaned MkDocs `{ #anchor-id }` syntax out of headings
  - Split oversized chunks (one was 32,750 chars) on paragraph boundaries, capped at 3000 chars, to stay under the embedding model's token limit and keep retrieval granularity sane
- [x] Embed chunks with `text-embedding-3-small`, store in ChromaDB — `src/embed.py`, 408 chunks in `data/chroma_db/`
- [x] Dense retrieval (top-k=10, cosine similarity) — `src/retrieval.py: dense_search`
- [x] Sparse retrieval (BM25 over same chunks) — `src/retrieval.py: sparse_search`
- [x] Fusion via Reciprocal Rank Fusion (RRF) — `src/retrieval.py: reciprocal_rank_fusion`
- [x] Manual sanity check with 5-10 queries — 3 test queries all returned correct sections (background tasks, HTTP status codes, OAuth2)
- [x] Grounded generation with inline citations `[1]`, `[2]`, etc. — `src/generate.py`, using `gpt-4o-mini`. Tested with "How do I add a background task in FastAPI?" — correct, cited answer with real code.

## Day 2 — Verification, Eval, UI, Polish
- [x] Citation verification (second LLM pass per citation) — `src/verify.py`. Splits answer into paragraphs (not sentences - avoids breaking code fences), verifies each cited claim against its source chunk with a separate `gpt-4o-mini` call.
- [x] Confidence score (retrieval relevance + citation coverage) — average of top-chunk cosine similarity and citation-coverage fraction. Found + fixed: Chroma collection wasn't actually configured for cosine space (was silently using default L2), re-embedded after fixing.
- [x] No-answer handling for low-confidence queries — already handled via the generation prompt's explicit instruction; verified with an out-of-scope question ("deploy to Kubernetes with Helm" - outside our tutorial-only corpus) which correctly declined instead of hallucinating.
- [x] 15-20 question eval set written by hand — `eval/questions.json`, 18 questions (15 answerable across background tasks, path/query/body params, errors, dependencies, security/JWT, cookies, headers, CORS, testing, SQL, file upload, middleware; 3 deliberately out-of-corpus to test honest no-answer behavior)
- [x] Eval scored: correctness, faithfulness, citation accuracy — `eval/run_eval.py`. **Results: Correctness 100%, Faithfulness 86%, Citation accuracy 100%, No-answer accuracy 100%** (full detail in `eval/results.json`)
  - Real failure mode found (good interview talking point): for the "declare a request body" question, the model cited both `body.md#Request Body` (general intro) and `body.md#Request body + path parameters` (specific section) for a claim specifically about combining path + body params. Verification correctly flagged the general intro chunk as not actually supporting that specific compound claim, while confirming the specific section did - a citation that was topically plausible but too broad for what it was attached to.
- [x] Streamlit UI (question input, answer + citations + retrieved chunks + confidence) — `src/app.py`. Verified end-to-end in a real browser: question in, cited answer with rendered code out, confidence metrics (69% relevance / 100% coverage / 84% confidence), citation verification checkmarks, and an expandable "retrieved chunks" section all working. Running at http://localhost:8501.
- [ ] README with eval numbers, architecture summary, setup instructions
- [ ] Screenshot/recording of a real query
- [ ] Pushed to GitHub
- [ ] (Optional) Dockerfile

## Log
- **2026-07-25**: Repo scaffolded (folders, requirements.txt, .env.example, .gitignore, DEV_GUIDE.md, PROGRESS.md). No code written yet. Next: pick corpus, set up environment, start ingestion.
- **2026-07-25**: OpenAI API key set up and added to `.env`. Corpus decided: FastAPI tutorial docs. Wrote and ran `src/ingest.py` — downloads docs from GitHub, resolves embedded code-snippet placeholders to real code, chunks by header, splits oversized chunks. Result: 408 chunks in `data/chunks.json`. Next: set up venv + install deps, then embed chunks into ChromaDB and build BM25 index (Day 1 afternoon).
- **2026-07-25**: Venv created, dependencies installed, VS Code pointed at `.venv`. Wrote `src/embed.py` (embeds chunks into ChromaDB) and `src/retrieval.py` (dense search, BM25 sparse search, RRF fusion, `hybrid_search`). Ran embedding (408/408 chunks). Sanity-checked with 3 manual queries — all returned correct sections. Wrote `src/generate.py` (formats numbered context, prompts `gpt-4o-mini` with citation + no-hallucination rules). Tested end-to-end - correct, cited, real-code answer. Day 1 complete. Next: Day 2 - citation verification, confidence scoring, eval set, Streamlit UI.
- **2026-07-25**: Wrote `src/verify.py` - independent citation verification (paragraph-level claim extraction, separate LLM call per citation) and a confidence score combining retrieval relevance + citation coverage. Caught and fixed a real bug: the Chroma collection was silently using default L2 distance instead of cosine (harmless for ranking since OpenAI embeddings are unit-length, but would have made the confidence score's math wrong) - fixed and re-embedded. Tested: normal question scores 84% confidence with 100% citation coverage; out-of-scope question (Kubernetes deployment, outside our tutorial-only corpus) correctly declines instead of hallucinating. Next: hand-written eval set (15-20 Q&A pairs).
- **2026-07-25**: Wrote `eval/questions.json` (18 hand-written Q&A pairs) and `eval/run_eval.py`. Final scores: Correctness 100%, Faithfulness 86%, Citation accuracy 100%, No-answer accuracy 100%. Found a real, explainable citation-verification failure (see above) worth using as an interview talking point. Next: Streamlit UI.
- **2026-07-25**: Wrote `src/app.py` (Streamlit UI). Verified in a real Chrome browser via the browser automation tool - asked "How do I add a background task in FastAPI?" and confirmed the rendered answer, confidence metrics, citation verification checkmarks, and retrieved-chunks expander all display correctly. Server left running at http://localhost:8501. Next: README + screenshot + push to GitHub (final polish).
