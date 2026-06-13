# Agent-Driven RAG System with Hybrid Search & Reranking

A production-style **Retrieval-Augmented Generation (RAG)** system built with **FastAPI**, combining **Hybrid Search (FAISS + BM25)**, **Cross-Encoder Reranking**, and a built-in **retrieval evaluation framework** to measure and improve search quality.

Each uploaded PDF gets a unique **document ID**, indexes are **persisted to disk**, and a **web UI** lets users upload documents and ask grounded questions with source citations.

---

## Highlights

- **Hybrid retrieval** — semantic (FAISS) + keyword (BM25) search combined
- **Cross-encoder reranking** — `ms-marco-MiniLM-L-6-v2` re-orders candidates before LLM generation
- **Retrieval evaluation** — offline benchmark with Hit Rate, MRR, NDCG, Precision, and Recall across 4 pipeline stages
- **Production features** — per-document indexes, FAISS persistence, rate limiting, Docker, web UI

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI, Uvicorn |
| LLM | Google Gemini (`gemini-2.5-flash-lite`) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector store | FAISS (persisted to disk) |
| Keyword search | BM25 (`rank-bm25`) |
| Reranker | CrossEncoder `ms-marco-MiniLM-L-6-v2` |
| PDF parsing | PyPDF + LangChain text splitters |

---

## Features

- Web UI for PDF upload and Q&A
- Per-document session IDs (isolated indexes per upload)
- FAISS + BM25 persistence (survives server restarts)
- Hybrid search + CrossEncoder reranking
- Grounded answers with source page citations
- Rate limiting on `/upload` and `/ask`
- **Offline retrieval evaluation** (Hit Rate, MRR, NDCG, Precision, Recall)
- Docker support

---

## Architecture

```
Browser UI (/)
      ↓
POST /upload → document_id
      ↓
Chunk → Embed → FAISS + BM25 → save to storage/
      ↓
POST /ask (document_id + question)
      ↓
Hybrid search (k=10) → CrossEncoder rerank (top 3) → Gemini → Answer + Sources
```

**Evaluation flow (offline, dev only):**

```
Labeled test questions (eval_dataset.json)
      ↓
Compare 4 stages: FAISS | BM25 | Hybrid | Hybrid+Rerank
      ↓
Compute IR metrics → Report which stage performs best
```

---

## Project Structure

```
├── main.py                    # FastAPI routes + web UI
├── rag_pipeline.py            # RAG logic, hybrid search, reranking, persistence
├── config.py                  # Environment settings
├── middleware.py              # Rate limiting
├── static/                    # Web frontend (HTML/CSS/JS)
├── evaluation/
│   ├── metrics.py             # Hit Rate, MRR, NDCG, Precision, Recall
│   └── run_eval.py            # CLI evaluation runner
├── eval_dataset.example.json  # Template for labeled eval questions
├── uploads/                   # Uploaded PDFs
├── storage/                   # Persisted FAISS indexes (per document_id)
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Quick Start (Local)

1. **Clone and install**
   ```bash
   git clone https://github.com/DevanshThakre07/agent-driven-rag-fastapi.git
   cd agent-driven-rag-fastapi
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and set GOOGLE_API_KEY
   ```

3. **Run the server**
   ```bash
   uvicorn main:app --reload
   ```

4. **Open the app**
   - Web UI: http://127.0.0.1:8000
   - API docs: http://127.0.0.1:8000/docs
   - Health check: http://127.0.0.1:8000/health

---

## Docker

1. **Configure environment**
   ```bash
   cp .env.example .env
   # Set GOOGLE_API_KEY
   ```

2. **Build and run**
   ```bash
   docker compose up --build
   ```

3. Open http://127.0.0.1:8000

`uploads/` and `storage/` are mounted as volumes so data persists across container restarts.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web UI |
| GET | `/health` | Health check |
| POST | `/upload` | Upload PDF → returns `document_id` |
| POST | `/ask` | Ask question using `document_id` |
| GET | `/documents` | List indexed documents |
| GET | `/docs` | Swagger API docs |

**Dev only** (when `ENABLE_DEV_ENDPOINTS=true`):

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/chunks` | List chunk IDs for building eval datasets |
| POST | `/evaluate` | Run retrieval metrics via API |

---

## Example API Usage

**Upload**
```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@uploads/your-document.pdf"
```

**Ask**
```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "document_id": "YOUR-DOCUMENT-ID",
    "question": "What is the information security policy?"
  }'
```

---

## Retrieval Evaluation Framework

This project includes an **offline evaluation pipeline** to measure retrieval quality — not just answer quality. This is used during development to validate that hybrid search and reranking improve results.

### Metrics implemented

| Metric | What it measures |
|--------|------------------|
| **Hit Rate@K** | Did at least one relevant chunk appear in top K? |
| **Precision@K** | What fraction of top K chunks are relevant? |
| **Recall@K** | What fraction of all relevant chunks were retrieved? |
| **MRR** | How high is the first relevant chunk ranked? |
| **NDCG@K** | Overall ranking quality (rewards higher-ranked relevant chunks) |

### Pipeline stages compared

| Stage | Description |
|-------|-------------|
| `faiss` | Semantic search only |
| `bm25` | Keyword search only |
| `hybrid` | FAISS + BM25 merged |
| `hybrid_rerank` | Hybrid → CrossEncoder rerank → top 3 (**production pipeline**) |

### How to run evaluation

1. **List chunk IDs** (to label your test set):
   ```bash
   python evaluation/run_eval.py --pdf uploads/your-document.pdf --list-chunks
   ```

2. **Create a labeled dataset**:
   ```bash
   cp eval_dataset.example.json eval_dataset.json
   ```
   Edit `eval_dataset.json` with real questions and matching `chunk_id` values.

3. **Run evaluation**:
   ```bash
   python evaluation/run_eval.py --pdf uploads/your-document.pdf --dataset eval_dataset.json
   ```

### Example output

```
Retrieval Evaluation Report
============================================================

[faiss]
  hit_rate@3        : 0.8333
  mrr               : 0.7639
  ndcg@3            : 0.6261

[bm25]
  hit_rate@3        : 1.0000
  mrr               : 0.8889

[hybrid]
  hit_rate@10       : 1.0000

[hybrid_rerank]
  hit_rate@3        : 1.0000
  mrr               : 0.9167
  ndcg@3            : 0.8339
  precision@3       : 0.4444
```

This confirms the **production pipeline (`hybrid_rerank`)** outperforms single-retriever baselines — a key engineering decision backed by metrics, not guesswork.

> **Note:** Evaluation is a **developer tool**. End users in production do not need labeled datasets; they simply upload PDFs and ask questions.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | — | Gemini API key (required, server-side only) |
| `ENV` | `development` | `development` or `production` |
| `ENABLE_DEV_ENDPOINTS` | auto | Enable `/evaluate` and `/chunks` |
| `MAX_UPLOAD_MB` | `15` | Max PDF upload size |
| `RERANK_SCORE_THRESHOLD` | `-2.0` | Min reranker score to use a chunk |
| `RATE_LIMIT_REQUESTS` | `60` | Max requests per IP per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate limit window |

---

## Production Checklist

- [ ] Set `ENV=production`
- [ ] Set `ENABLE_DEV_ENDPOINTS=false`
- [ ] Set `GOOGLE_API_KEY` on your host (Render, Docker, etc.)
- [ ] Use persistent disk/volumes for `storage/` and `uploads/`
- [ ] Redeploy and re-upload PDFs after major updates

---

## How It Works

1. User uploads a PDF via the web UI or API
2. System returns a unique `document_id`
3. PDF is chunked (2000 chars, 300 overlap), embedded, and indexed (FAISS + BM25)
4. Index is saved to `storage/{document_id}/`
5. User asks questions with that `document_id`
6. Hybrid search retrieves 10 candidates; reranker selects top 3
7. Gemini generates an answer using only retrieved context
8. Response includes answer + source pages

---

## Completed & Future Work

**Completed**
- [x] Hybrid search (FAISS + BM25)
- [x] Cross-encoder reranking
- [x] FAISS persistence + per-document session IDs
- [x] Retrieval evaluation framework (Hit Rate, MRR, NDCG, etc.)
- [x] Web frontend
- [x] Docker deployment
- [x] Rate limiting

**Planned**
- [ ] LangGraph-based agent workflow
- [ ] Cloud storage (S3) for indexes
- [ ] Chat history / follow-up questions

---

## Live Demo

- Web UI / API: https://agent-driven-rag-system-with-fastapi1.onrender.com/docs

> After deploying, re-upload PDFs and use the `document_id` returned from `/upload`.

---

## Author

**Devansh Thakre**

- GitHub: https://github.com/DevanshThakre07
- LinkedIn: https://www.linkedin.com/in/devansh-thakre/
