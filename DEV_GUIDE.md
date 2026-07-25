# Dev Guide — RAG Pipeline with Hybrid Search

Companion to `RAG_Pipeline_Weekend_Build.md` (the spec). This file is the practical "how do I actually run this" doc — update it as the real setup solidifies.

## Project Structure
```
Project 1/
├── RAG_Pipeline_Weekend_Build.md   # original spec/plan
├── DEV_GUIDE.md                    # this file
├── PROGRESS.md                     # build checklist + running log
├── requirements.txt
├── .env.example                    # copy to .env and fill in keys
├── src/                            # pipeline code (ingestion, retrieval, generation, verification)
├── data/                           # your chosen corpus (docs to ingest)
└── eval/                           # hand-written eval Q&A set + scoring
```

## One-Time Setup
1. Python 3.13 is already installed. **Use `py`, not `python`** — on this machine
   the bare `python` command is intercepted by a Windows Store alias stub that
   does nothing. `py` correctly resolves to the real interpreter
   (`C:\Users\tedla\AppData\Local\Programs\Python\Python313\python.exe`).
2. Create a virtual environment:
   ```
   py -m venv .venv
   .venv\Scripts\activate      # Windows
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and fill in:
   - `OPENAI_API_KEY` — used for embeddings (`text-embedding-3-small`), and optionally generation.
   - `ANTHROPIC_API_KEY` — used for generation if we go with Claude instead of GPT-4o.

## Key Concepts (for reference while building)
- **Dense retrieval**: embed the query, compare against embedded chunks by cosine similarity (ChromaDB does this for you).
- **Sparse retrieval (BM25)**: keyword-overlap scoring — no embeddings involved, good at exact terms (function names, error codes) that embeddings often miss.
- **RRF (Reciprocal Rank Fusion)**: combines two ranked lists into one by scoring each item as `1 / (k + rank)` summed across both lists, rewarding items ranked highly in either list. Simple, no tuning of weights required.
- **Citation verification**: a second, separate LLM call that checks "does chunk X actually support claim Y" — decoupled from generation so verification isn't just the same model agreeing with itself.

## Running Things (fill in as they're built)
- Ingest corpus: `python src/ingest.py` *(not yet built)*
- Run a query end-to-end: `python src/query.py "your question"` *(not yet built)*
- Launch the UI: `streamlit run src/app.py` *(not yet built)*
- Run the eval set: `python eval/run_eval.py` *(not yet built)*

## Notes
- Corpus choice is still open — spec recommends a public API/framework's docs (FastAPI, Stripe, Pydantic) over personal course material, for interview recognizability.
- Remember: the goal per the spec is to understand every decision (why RRF, why this chunk size, why separate verification) well enough to defend it live — walk through the reasoning while building, don't just accept generated code.
