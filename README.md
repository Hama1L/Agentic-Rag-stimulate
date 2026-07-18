# RAG from scratch — starter

A minimal, framework-free RAG pipeline. Every stage is plain Python so you can
see exactly what's happening, instead of it being hidden behind LangChain/LlamaIndex.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in this folder:

```
OPENAI_API_KEY=your-key-here
```

## How the files map to the pipeline

| File            | Stage(s)              | What it does                                      |
|------------------|------------------------|----------------------------------------------------|
| `docs/`          | 1. Ingest              | Drop your `.txt` files here                        |
| `utils.py`       | 2. Chunk, 3. Embed, 6. Generate | Shared logic used by both scripts        |
| `build_index.py` | 1–4 (Ingest → Store)   | Reads docs, chunks, embeds, builds the FAISS index  |
| `query.py`       | 5–6 (Retrieve → Generate) | Answers questions using the index               |

## Run it

```bash
# 1. Add .txt files to docs/, then build the index
python build_index.py

# 2. Ask questions against it
python query.py
```

## What's deliberately left out (on purpose)

This starter skips things you should add once the basics work, not before:

- **PDF/Word ingestion** — currently `.txt` only. Add PyMuPDF once you're ready for Stage 1 to matter.
- **Metadata beyond source filename** — no page numbers yet.
- **Hybrid search / reranking** — pure vector search only.
- **Any framework** — once this works end to end, rebuild `query.py` using
  LangChain and compare. You'll actually understand what it's doing for you.

## Next step after this works

Wrap `build_index.py` and `query.py`'s logic into a small FastAPI app with two
endpoints (`/ingest`, `/query`), so it becomes a service your Next.js app can
call — matching the architecture in the roadmap.
# Agentic-Rag-stimulate
A minimal, framework-free RAG pipeline. Every stage is plain Python so you can see exactly what's happening, instead of it being hidden behind LangChain/LlamaIndex.
