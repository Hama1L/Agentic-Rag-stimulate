"""
Stages 1–4: INGEST -> CHUNK -> EMBED -> STORE

Run this whenever you add or change files in docs/.
Drop plain .txt files into docs/ before running (see docs/README_FIRST.txt).

    python build_index.py
"""

import json
import os
import numpy as np
import faiss
from dotenv import load_dotenv

from utils import chunk_text, embed_texts

load_dotenv()

DOCS_DIR = "docs"
INDEX_PATH = "index.faiss"
METADATA_PATH = "metadata.json"


def load_documents():
    """Stage 1: INGEST — read every .txt file in docs/ into memory."""
    docs = []
    for filename in os.listdir(DOCS_DIR):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(DOCS_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            docs.append({"source": filename, "text": f.read()})
    return docs


def main():
    docs = load_documents()
    if not docs:
        print(f"No .txt files found in {DOCS_DIR}/. Add some documents first.")
        return

    print(f"Loaded {len(docs)} document(s).")

    # Stage 2: CHUNK
    all_chunks = []  # each item: {"text": ..., "source": ...}
    for doc in docs:
        pieces = chunk_text(doc["text"])
        for piece in pieces:
            all_chunks.append({"text": piece, "source": doc["source"]})

    print(f"Split into {len(all_chunks)} chunk(s).")

    # Stage 3: EMBED (batch in groups of 100 to keep requests reasonable)
    vectors = []
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = [c["text"] for c in all_chunks[i:i + batch_size]]
        vectors.extend(embed_texts(batch))
        print(f"Embedded {min(i + batch_size, len(all_chunks))}/{len(all_chunks)}")

    vectors = np.array(vectors, dtype="float32")

    # Stage 4: STORE — FAISS flat index (exact search, no server needed)
    dimension = vectors.shape[1]
    print(f"Storing {len(vectors)} vectors of dimension {dimension} in {INDEX_PATH}...")
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    faiss.write_index(index, INDEX_PATH)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nIndex built: {INDEX_PATH} ({index.ntotal} vectors)")
    print(f"Metadata saved: {METADATA_PATH}")


if __name__ == "__main__":
    main()
