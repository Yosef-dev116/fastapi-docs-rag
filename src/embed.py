"""Embed all chunks with OpenAI and store them in a local ChromaDB collection."""

import json
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
CHUNKS_PATH = DATA_DIR / "chunks.json"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "fastapi_docs"

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100

client = OpenAI()


def embed_batch(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def main():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    try:
        existing = chroma_client.get_collection(COLLECTION_NAME)
        if existing.count() == len(chunks):
            print(f"Collection already has all {len(chunks)} chunks embedded, skipping.")
            return
        print(f"Collection has {existing.count()} chunks but chunks.json has {len(chunks)} - rebuilding.")
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    # Explicit cosine space: Chroma defaults to squared L2, which happens to rank
    # identically for OpenAI's unit-length embeddings, but makes the raw distance
    # numbers meaningless as a similarity score. Cosine distance (0=identical, 2=opposite)
    # converts cleanly to a similarity via `1 - distance`, which the confidence score uses.
    collection = chroma_client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    ids = [f"chunk-{i}" for i in range(len(chunks))]
    documents = [c["content"] for c in chunks]
    metadatas = [
        {
            "source": c["source"],
            "heading": c["heading"],
            "chunk_index": c["chunk_index"],
        }
        for c in chunks
    ]

    print(f"Embedding {len(chunks)} chunks in batches of {BATCH_SIZE}...")
    for start in range(0, len(chunks), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(chunks))
        embeddings = embed_batch(documents[start:end])
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings,
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  embedded {end}/{len(chunks)}")

    print(f"Done. Collection now has {collection.count()} chunks, stored in {CHROMA_DIR}")


if __name__ == "__main__":
    main()
