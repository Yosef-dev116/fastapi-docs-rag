"""Download the FastAPI tutorial docs and split them into header-based chunks."""

import json
import re
import urllib.error
import urllib.request
from pathlib import Path

REPO_TREE_URL = "https://api.github.com/repos/fastapi/fastapi/git/trees/master?recursive=1"
RAW_BASE = "https://raw.githubusercontent.com/fastapi/fastapi/master/"
DOCS_PREFIX = "docs/en/docs/tutorial/"

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
CHUNKS_PATH = DATA_DIR / "chunks.json"


def list_tutorial_paths() -> list[str]:
    with urllib.request.urlopen(REPO_TREE_URL) as resp:
        tree = json.load(resp)
    return sorted(
        t["path"]
        for t in tree["tree"]
        if t["path"].startswith(DOCS_PREFIX) and t["path"].endswith(".md")
    )


def download_raw(repo_path: str) -> str:
    """Fetch one file's raw text from the repo, caching it under data/raw/."""
    local_path = RAW_DIR / repo_path.replace("/", "__")
    if local_path.exists():
        return local_path.read_text(encoding="utf-8")
    with urllib.request.urlopen(RAW_BASE + repo_path) as resp:
        text = resp.read().decode("utf-8")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_text(text, encoding="utf-8")
    return text


def download_docs(paths: list[str]) -> dict[str, str]:
    """Return {path: markdown_text}, caching each file to data/raw/ so re-runs don't re-download."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    return {path: download_raw(path) for path in paths}


SNIPPET_PATTERN = re.compile(r"\{\*\s*(\S+\.py)[^*]*\*\}")


def inline_code_snippets(text: str) -> str:
    """Replace '{* ../../docs_src/x/y.py hl[1,13] *}' placeholders with the actual code.

    The docs build system resolves these relative to the doc file's location, but the
    referenced .py files actually live at the repo root under docs_src/ regardless of
    how many '../' segments precede it, so we just take everything from 'docs_src/' on.
    """

    def replace(match: re.Match) -> str:
        relative_path = match.group(1)
        if "docs_src/" not in relative_path:
            return match.group(0)
        repo_path = relative_path[relative_path.index("docs_src/") :]
        try:
            code = download_raw(repo_path)
        except urllib.error.HTTPError:
            return match.group(0)
        return f"```python\n{code.strip()}\n```"

    return SNIPPET_PATTERN.sub(replace, text)


def chunk_markdown(path: str, text: str) -> list[dict]:
    """Split on '#'/'##' headers. Each chunk keeps its heading + the text under it."""
    lines = text.splitlines()
    chunks = []
    current_heading = "(intro)"
    current_lines: list[str] = []

    def flush():
        content = "\n".join(current_lines).strip()
        if content:
            chunks.append(
                {
                    "source": path,
                    "heading": current_heading,
                    "content": content,
                    "chunk_index": len(chunks),
                }
            )

    for line in lines:
        if re.match(r"^#{1,2}\s+", line):
            flush()
            heading = line.lstrip("#").strip()
            current_heading = re.sub(r"\s*\{\s*#[\w-]+\s*\}\s*$", "", heading)
            current_lines = []
        else:
            current_lines.append(line)
    flush()
    return chunks


MAX_CHUNK_CHARS = 3000


def split_oversized(chunks: list[dict]) -> list[dict]:
    """Split any chunk over MAX_CHUNK_CHARS on blank-line paragraph boundaries.

    Keeps the same source/heading so citations still point to the right section;
    adds a sub-index so each piece stays traceable to its position in the page.
    """
    result = []
    for chunk in chunks:
        content = chunk["content"]
        if len(content) <= MAX_CHUNK_CHARS:
            result.append(chunk)
            continue

        paragraphs = content.split("\n\n")
        pieces: list[str] = []
        current = ""
        for para in paragraphs:
            if current and len(current) + len(para) + 2 > MAX_CHUNK_CHARS:
                pieces.append(current)
                current = para
            else:
                current = f"{current}\n\n{para}" if current else para
        if current:
            pieces.append(current)

        for i, piece in enumerate(pieces):
            result.append({**chunk, "content": piece, "sub_index": i})
    return result


def main():
    paths = list_tutorial_paths()
    print(f"Found {len(paths)} tutorial doc files")

    docs = download_docs(paths)
    print(f"Downloaded/cached {len(docs)} files into data/raw/")

    all_chunks = []
    for path, text in docs.items():
        text = inline_code_snippets(text)
        all_chunks.extend(chunk_markdown(path, text))

    all_chunks = split_oversized(all_chunks)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_PATH.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_chunks)} chunks to {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
