# What We've Built So Far — Explained in Plain English

This is a walkthrough of everything done on this project up to now, written for
someone who doesn't already know what a "RAG pipeline" or "embedding" is. If
you already understand a section, skip ahead.

## The big idea: what are we even building?

Imagine you have a huge pile of technical documentation — in our case, the
official FastAPI (a Python web framework) tutorial docs. Now imagine you want
to ask it questions in plain English, like "how do I add a background task?"
and get back a real answer with the exact code you need, plus a note saying
*where* in the docs that answer came from (so you can double check it, and so
the system can't just make things up).

That's what a **RAG pipeline** is: **R**etrieval-**A**ugmented **G**eneration.
"Retrieval" means finding the relevant pieces of documentation for a question.
"Generation" means using an AI model to turn those pieces into a proper
written answer. "Augmented" just means the AI isn't answering from its own
memory alone — it's given the actual real documents to read first, the same
way you'd hand someone a manual and say "look this up and tell me the answer,"
rather than asking them to guess from memory.

This matters because AI models can "hallucinate" — confidently state
something false. By forcing the model to answer only from real retrieved
text, and by making it cite exactly which chunk of text supports each part of
its answer, we get answers we can actually trust and verify.

## What we've done, step by step

### 1. Picked what documents to use (the "corpus")

We needed a real, substantial set of documents to search through — not just
one small file. We chose the official FastAPI tutorial docs (the section of
their documentation that teaches you how to use the framework), pulled
directly from FastAPI's own GitHub repository. That's 51 separate documentation
pages covering things like handling background tasks, security, databases,
cookies, and so on.

We picked FastAPI specifically because it's a well-known, recognizable tool —
if you're showing this project to someone in a job interview, they don't need
you to explain what FastAPI is first.

### 2. Downloaded the documents

We wrote a small Python program (`src/ingest.py`) that automatically fetches
all 51 of those documentation pages from the internet and saves them to your
computer, in a folder called `data/raw/`. This way we only have to download
them once — if we run the program again, it reuses the saved copies instead
of re-downloading.

### 3. Broke the documents into "chunks"

Here's a key idea in RAG systems: you don't feed an AI model the entire 51-page
documentation set every time someone asks a question — that would be slow,
expensive, and the important part would get lost in the noise. Instead, you
break the documents into small pieces ("chunks"), and later you'll only pull
out the 5-10 chunks that are actually relevant to a given question.

We chunked by **headings** — every time the document had a section title
(like "## Create a task function"), we started a new chunk. This means each
chunk is a self-contained, focused piece of documentation about one specific
topic, rather than an arbitrary slice of text that might cut a sentence in
half.

Each chunk keeps track of metadata: which file it came from, what the section
heading was, and its position in the document. This matters later — when the
system answers a question and cites "[1]", we need to be able to say
*exactly* which section of which page that citation points to.

**A real problem we found and fixed:** FastAPI's documentation has a special
shortcut where instead of writing code directly in the docs, they write a
placeholder like `{* some/file.py *}` that tells their website-building tool
"go grab the actual code from this other file and show it here." When we
first downloaded and chunked the docs, we ended up with those raw placeholders
still in the text instead of actual code — meaning over half our chunks were
missing the code examples entirely! We fixed this by teaching our program to
notice those placeholders, go fetch the real code file they're pointing to,
and paste the actual code in. This was an important fix: for a documentation
site like FastAPI's, the code examples usually *are* the answer to someone's
question.

We also cleaned up some formatting noise (leftover technical syntax in
headings) and made sure no single chunk was too big — one chunk was
originally over 32,000 characters long (nearly an entire page by itself),
which is both bad for search relevance (a giant chunk makes it hard to tell
what it's really "about") and risky because AI embedding models have a
maximum size they can process at once. We split anything too large into
smaller pieces at natural paragraph breaks.

**End result of this step:** 408 clean, focused chunks of documentation,
saved in a file called `data/chunks.json`, ready to be searched.

### 4. Set up the coding environment

Before writing more code, we made sure the computer was properly set up:

- Confirmed **Python** (the programming language everything is written in) is
  installed and working — we discovered the plain `python` command on this
  machine is broken (intercepted by an empty Windows Store shortcut), so we
  use `py` or the direct install path instead.
- Created a **virtual environment** — think of this as a private, isolated
  toolbox just for this project, so the specific versions of software
  libraries this project needs don't conflict with anything else on your
  computer or any other project.
- Installed all the software libraries (packages) this project depends on
  into that toolbox: things for talking to OpenAI's AI models, storing and
  searching embeddings, doing keyword search, and building a simple web
  interface.
- Pointed **VS Code** (the code editor) at that same toolbox, so when you open
  a terminal inside VS Code, it automatically uses the right environment.

### 5. Set up billing and an API key with OpenAI

To actually use AI models (for turning text into "embeddings" — more on that
next — and for generating answers), we need an account with OpenAI and a way
to pay for usage, since these aren't free. You created an account, added $5 of
credit (turned off auto-recharge, so you'll never be charged more than that
without deciding to), and created a private "API key" — a secret password-like
string that lets our code make requests to OpenAI on your behalf. That key now
lives in a file called `.env`, which is deliberately excluded from ever being
uploaded to GitHub (so nobody else can see or use your key).

We also caught and fixed a near-mistake here: the key was briefly saved into
a file named `.env.example` instead of `.env`. The `.example` file is meant to
be a public template (safe to share, no real secrets) that gets uploaded to
GitHub — so if we hadn't caught this, your real key could have ended up
visible to the public. It's fixed now: `.env` (private, hidden from git) has
the real key, and `.env.example` (public template) is blank again.

### 6. Made the documents actually searchable ("embeddings" + ChromaDB)

Up to this point we'd only *prepared* the documents — nothing had been
searched yet, and no AI model had been used. This step made search possible.

We sent each of the 408 chunks to an OpenAI AI model whose only job is to read
a piece of text and convert its *meaning* into a long list of numbers (called
a "vector" or "embedding"). The key property: chunks with similar meaning end
up with similar numbers, even if they don't share the same words. We stored
all 408 of these number-lists in **ChromaDB**, a small local database built
specifically for searching by "which of these vectors is closest to my
vector" — this is what lets you later ask a question and immediately get back
the chunks that are *about* the same thing, not just the ones containing the
same words.

This is the first step that actually costs money (a fraction of a cent for
all 408 chunks), since it requires calling OpenAI's API.

### 7. Built keyword search too (BM25), and combined both ("hybrid search")

Meaning-based search is powerful but has a weak spot: exact technical terms.
If someone searches for a specific function name or error code, a
meaning-based search can sometimes miss it, because "meaning" isn't really
what a function name is about. So we also built a second, much older and
simpler kind of search called **BM25** — pure keyword-overlap scoring, no AI
involved at all. It's excellent at exact-term matching.

We then combined ("fused") the results of both searches using a technique
called **Reciprocal Rank Fusion (RRF)**: each chunk gets a small score based
on how high it ranked in *each* list (rank 1 scores more than rank 2, and so
on), and the scores from both lists get added together. A chunk that ranks
well in both searches wins; a chunk that only one method liked still gets a
fair chance. This "search two ways and combine the results" approach is what
"hybrid search" means, and it's the core technical idea of this whole
project.

**We tested it with real questions** before building anything further on top
of it — for example, asking "how do I run something after sending a response
to the client" correctly surfaced the "Background Tasks" documentation
section as the top result, even though the question doesn't share any of
those exact words. That's the meaning-based half of the search proving it
works.

### 8. Generated real answers, with citations, grounded in the retrieved docs

This is where an AI model finally writes an actual answer. For a given
question, we:

1. Run hybrid search to get the 6 most relevant chunks.
2. Hand all 6 chunks to an AI model (`gpt-4o-mini` — a fast, inexpensive
   model, plenty capable for this), each one numbered `[1]`, `[2]`, etc.
3. Instruct the model with strict rules: **only** answer using the provided
   chunks, **cite** which numbered chunk supports every claim you make, and
   if the chunks don't actually cover the question, say so honestly instead
   of guessing.

We tested this with the question "How do I add a background task in
FastAPI?" and got back a correct, well-organized answer, including real
working code, with citations like `[1][2][4]` pointing at the exact
documentation sections that back up each part of the answer. No hallucinated
information, no missing code — exactly what a RAG system is supposed to
deliver.

**This completes "Day 1" of the weekend plan**: ingestion, hybrid retrieval,
and grounded generation are all working end-to-end.

### 9. Added a second AI pass that fact-checks the first one (citation verification)

Here's a subtle problem with what we'd built so far: the model *says* "[1]
supports this claim," but nothing was actually checking that this is true. An
AI model can cite a plausible-looking chunk without the chunk really backing
up the specific claim. So we added a second, independent AI call whose only
job is to check, for each individual claim in the answer, "does the chunk it
cites actually support this specific sentence?" It's a completely separate
call from the one that wrote the answer — like having a different person
double-check your work rather than asking you to re-check it yourself.

**A real design problem we hit and fixed along the way:** our first attempt
at splitting the answer into individual claims used sentence-ending
punctuation (periods, question marks) as the dividing line. This breaks
badly when the answer contains a fenced code block, because code has plenty
of periods and colons that aren't sentence endings — so the entire
introduction + code example + concluding sentence all got glued together
into one giant "claim" instead of being split cleanly. We fixed this by
switching to splitting on paragraph breaks instead — a deliberate, coarser,
but much more reliable boundary that doesn't fight with code formatting.

**A second real bug we caught:** the confidence score (see below) needed a
similarity score between the question and the best-matching chunk. That
similarity comes from our vector database (ChromaDB), which has a setting for
*how* it measures "distance" between two vectors. We discovered our database
was silently using its default distance measurement (squared Euclidean
distance) instead of the cosine similarity we'd assumed and documented in our
own code comments. In this particular case it turned out not to break
anything — OpenAI's embeddings happen to all be the same length ("unit
length"), which mathematically makes those two distance measurements agree on
*ranking* — but the actual raw numbers meant something different than we
thought, which would have made the confidence score's math wrong. We fixed
the database's configuration explicitly and re-embedded all 408 chunks (a
few cents, since embeddings aren't reusable across a config change).

### 10. Built a confidence score

We combined two numbers into one simple 0-100% confidence score for each
answer:
- **Retrieval relevance**: how similar the best-matching chunk was to the
  question (from the corrected cosine similarity above).
- **Citation coverage**: what fraction of the answer's citations passed the
  fact-check from step 9.

If the model declines to answer at all (see below), there's no citation to
score, so we report that as its own distinct case rather than a
misleading "0% confidence."

### 11. Tested the honest "I don't know" behavior

We deliberately asked a question our corpus can't answer — "how do I deploy
FastAPI to Kubernetes with a Helm chart?" (we only ingested the *tutorial*
docs, not the *deployment* docs, on purpose, to keep the weekend scope
manageable). The system correctly responded "I don't have enough information
in the docs to answer this" instead of making something up. This is exactly
the safety behavior a real RAG system needs — for a normal, well-covered
question ("how do I add a background task?") we saw 100% citation coverage,
69% retrieval relevance, and an 84% overall confidence score.

### 12. Wrote a real eval set and got actual accuracy numbers

Up to now we'd only tested the system with a handful of one-off questions.
That's fine for spot-checking, but it's not evidence — anyone can cherry-pick
a couple of good examples. So we wrote 18 real question/answer pairs by hand:
15 questions that genuinely can be answered from our corpus (covering a wide
spread of topics — background tasks, path/query parameters, request bodies,
error handling, security with JWT tokens, cookies, headers, CORS, testing,
databases, file uploads, middleware), plus 3 questions we deliberately picked
because they're *not* covered by our corpus (Kubernetes deployment, OpenAPI
webhooks, WebSockets — all real FastAPI features, just not in the tutorial
docs we chose to ingest). Those 3 exist specifically to check that the system
says "I don't know" instead of confidently making something up when it
shouldn't know.

We ran every single question through the entire pipeline (retrieval,
generation, and citation verification) and scored four things automatically:

- **Correctness (100%)**: does the answer actually contain the key facts we'd
  expect? (For example, does the answer to "how do I add a background task"
  actually mention `BackgroundTasks`?)
- **Citation accuracy (100%)**: did the system cite the *correct* documentation
  section, not just some plausible-sounding one?
- **Faithfulness (86%)**: what fraction of individual cited claims passed the
  independent fact-check from earlier? This is the only score that wasn't
  100%, and that's actually a good thing to be able to point to and explain
  rather than something to hide.
- **No-answer accuracy (100%)**: did the system correctly refuse to answer all
  3 of the deliberately unanswerable questions, instead of hallucinating?

**A genuinely interesting, explainable case the eval caught:** for the
question "how do I declare a request body using a Pydantic model," the
system cited two different sections of the same doc page for the same
sentence — one general introductory section, and one more specific section
about combining a path parameter with a request body. The fact-checker
correctly noticed that the *general* section didn't actually support that
*specific* combined claim (about path + body parameters together), even
though it's clearly about the same broad topic — while the more specific
section did support it. In other words: the system caught itself citing a
"close enough, but not quite precise enough" source. This is a great, honest
example to have ready for an interview — it shows the verification step is
doing real work, not just rubber-stamping everything the first model says.

### 13. Built a real web page for it (Streamlit)

Everything up to this point only worked if you ran a Python script from a
terminal — not something a recruiter or anyone else could casually click
through. So we built a small web page using **Streamlit**, a Python tool that
turns a plain script into a browser-based app without needing to know web
development (no HTML/CSS/JavaScript required).

The page has a single text box: type a question, and it shows the generated
answer (with the code formatted properly, not as plain text), three
confidence numbers side by side (retrieval relevance, citation coverage,
overall confidence), a green-checkmark/red-X breakdown of every citation and
whether it was verified, and a collapsible section showing the actual raw
document chunks that were retrieved — so a curious reviewer can see exactly
what evidence the system had available, not just trust the final answer
blindly.

**We didn't just write the code and assume it works** — we actually started
the web server and opened it in a real Chrome browser to test it, the same
way a real user would. We typed in "How do I add a background task in
FastAPI?" and confirmed everything rendered correctly: the formatted answer,
the 69% / 100% / 84% confidence numbers, the citation checkmarks, and the
expandable chunk viewer all worked exactly as intended on the first real try.

The web page is currently running at `http://localhost:8501` on your
computer — open that address in any browser to try it yourself.

## What's left: final polish

The core project is functionally complete and working end-to-end, with real
accuracy numbers to back it up. What's left is packaging it for other people
to see:

- A proper `README.md` with the eval numbers up front, a one-paragraph
  architecture explanation, and setup instructions.
- A screenshot or short screen recording of the app answering a real
  question.
- Pushing the whole project to GitHub.
- (Optional, if there's time) A single Dockerfile so anyone can run it
  without setting up Python themselves.

---
*Written 2026-07-25, updated same day after building and browser-testing the
Streamlit UI. Companion to `DEV_GUIDE.md` (technical setup reference) and
`PROGRESS.md` (task checklist + running log) in this same folder.*
