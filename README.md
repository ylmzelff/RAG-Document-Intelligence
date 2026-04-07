# Multi-Agent Document Intelligence API

Local-first, free-to-run document Q&A platform with citation-ready RAG architecture.

## What's Inside

| Layer                   | What it does                                                |
| ----------------------- | ----------------------------------------------------------- |
| **FastAPI backend**     | REST API, tracing middleware, lifespan table init           |
| **pgvector / Postgres** | Vector store — documents, chunks, embeddings (HNSW index)   |
| **Ollama**              | Local LLM (`llama3.2:1b`) + embeddings (`nomic-embed-text`) |
| **RAG pipeline**        | Ingest → chunk → embed → store → retrieve → generate        |
| **Frontend**            | Vanilla-JS UI — ingest, ask, citations, trace id            |

## Project Structure

```text
multi-agent-doc-intel/
  backend/
    app/
      config.py          # All settings via env vars
      main.py            # FastAPI app, lifespan, tracing middleware
      providers/         # LLM + Embedding provider abstraction (Ollama / OpenAI)
      rag/
        chunker.py       # Sliding-window word-boundary chunker
        storage.py       # DB helpers for documents / chunks / embeddings
        ingestion.py     # Ingest pipeline with tracing spans
        retrieval.py     # Vector similarity search with tracing span
        router.py        # POST /v1/ingest  POST /v1/qa
      tracing/
        storage.py       # Trace + span DB helpers
    tests/               # 18 passing tests (chunker, ingest, qa, health)
  frontend/
    index.html           # Full MVP UI (no framework)
  docker-compose.yml
  .env                   # Local config (copy from .env.example)
  .env.example
```

## Quick Start

### Prerequisites

- Docker Desktop running
- [Ollama](https://ollama.com) installed and running

### 1 — Pull required models

```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

### 2 — Configure environment

```bash
cp .env.example .env   # already done if .env exists
```

### 3 — Start services

```bash
docker compose up --build
```

### 4 — Check API

- Health: http://localhost:8000/health
- DB health: http://localhost:8000/health/db
- Swagger: http://localhost:8000/docs

### 5 — Open UI

```bash
cd frontend
npm install
npm run dev
```

→ http://localhost:5173

## API Reference

### POST /v1/ingest

Ingest a plain-text or markdown document into the vector store.

```json
{
  "source_name": "my_report.txt",
  "content": "Full document text here…"
}
```

Response `201`:

```json
{ "document_id": 1, "chunk_count": 5, "trace_id": "..." }
```

### POST /v1/qa

Answer a question using RAG over all ingested documents.

```json
{ "question": "What are the main findings?", "debug": false }
```

Response `200`:

```json
{
  "answer": "The main findings are…  [1]",
  "citations": [
    {
      "source_name": "my_report.txt",
      "chunk_index": 0,
      "chunk_text": "…",
      "similarity": 0.87
    }
  ],
  "trace_id": "..."
}
```

Set `"debug": true` to include `retrieved_chunks` in the response.

## Run Tests

```bash
cd backend
pytest -v
```

## Configuration (env vars)

| Variable                   | Default            | Description                                        |
| -------------------------- | ------------------ | -------------------------------------------------- |
| `LLM_PROVIDER`             | `ollama`           | `ollama` or `openai`                               |
| `OLLAMA_MODEL`             | `llama3.2:1b`      | Ollama LLM model                                   |
| `OLLAMA_EMBED_MODEL`       | `nomic-embed-text` | Ollama embedding model                             |
| `OPENAI_API_KEY`           | _(blank)_          | Required when provider=openai                      |
| `RAG_CHUNK_SIZE`           | `600`              | Max chars per chunk                                |
| `RAG_CHUNK_OVERLAP`        | `100`              | Overlap chars between chunks                       |
| `RAG_TOP_K`                | `5`                | Number of chunks retrieved per query               |
| `RAG_SIMILARITY_THRESHOLD` | `0.3`              | Minimum cosine similarity                          |
| `RAG_EMBED_DIM`            | `768`              | Embedding dimension (nomic=768, openai small=1536) |
