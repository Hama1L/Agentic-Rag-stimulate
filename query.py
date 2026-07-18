"""
Stages 5–6: RETRIEVE -> GENERATE

Run after build_index.py has created index.faiss + metadata.json.

    python query.py
"""

import json
import numpy as np
import faiss
from dotenv import load_dotenv

from utils import embed_texts, generate_answer

load_dotenv()

INDEX_PATH = "index.faiss"
METADATA_PATH = "metadata.json"
TOP_K = 4


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return index, metadata


def retrieve(question, index, metadata, k=TOP_K):
    """Stage 5: RETRIEVE — embed the question, search the index."""
    query_vector = np.array(embed_texts([question]), dtype="float32")
    distances, indices = index.search(query_vector, k)

    results = []
    for idx in indices[0]:
        if idx == -1:
            continue
        results.append(metadata[idx])
    return results


def main():
    try:
        index, metadata = load_index()
    except Exception:
        print("No index found. Run build_index.py first.")
        return

    print("RAG query loop. Type a question, or 'quit' to exit.\n")

    while True:
        question = input("Q: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        retrieved = retrieve(question, index, metadata)

        print("\n--- Retrieved chunks ---")
        for i, chunk in enumerate(retrieved):
            preview = chunk["text"][:80].replace("\n", " ")
            print(f"[{i+1}] {chunk['source']}: {preview}...")

        answer = generate_answer(question, retrieved)
        print(f"\nA: {answer}\n")


if __name__ == "__main__":
    main()
