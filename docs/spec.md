# Personal AI OS: v1 Specification

Status: Approved (2026-12-29)

## 1. Goal
- Ask questions about your own documents and get cited answers from a model running locally on a 16 GB Apple Silicon Mac.
- Daily-use tool first; clean enough to show others.

## 2. Scope
In scope:
- Upload, list and delete documents (PDF, DOCX, Markdown, TXT)
- Chat with streamed answers and citations
- Local inference and local embeddings

Out of scope:
- Agents, fine-tuning, resume analysis, coding assistant
- Login, multiple users, cloud deployment
- OCR for scanned files
- Redis, Adminer
- Non-English documents

## 3. Stack
- Model: Qwen3.5-4B, MLX 4-bit, served natively with `mlx-lm`, thinking mode off. Compare with 8-bit only if 4-bit answer quality falls short.
- Embeddings: `BAAI/bge-small-en-v1.5` (384 dimensions), run locally
- Backend: Python, FastAPI, Alembic
- PDF parsing: `pypdf`. DOCX parsing: `python-docx`.
- Frontend: Next.js, TypeScript
- Data: PostgreSQL with pgvector, in Docker

## 4. Behaviour

### 4.1 Ingestion
- Validate file type, content and size (limit 20 MB)
- Deduplicate on SHA-256 of the original file bytes, not on filename
- Status: `pending` -> `processing` -> `indexed` or `failed` (with an error message)
- Uploading a file whose earlier ingestion failed retries it
- Chunks are written in one transaction; partially processed documents are never searchable
- Chunk size: about 400 tokens (BGE limit is 512)
- Keep source location: page (PDF), heading (DOCX, Markdown), offsets (TXT)

### 4.2 Retrieval
- Vector search (cosine, normalised embeddings, BGE query prefix): top 20
- PostgreSQL full-text search: top 20
- Merge with reciprocal rank fusion; keep top 5
- Top-K and RRF parameters are configurable
- Only `indexed` documents are searched

### 4.3 Answering
- Streamed with Server-Sent Events
- Each citation names the file and page, section or offset, and maps to a retrieved chunk
- The model never supplies page numbers; code attaches them from chunk metadata
- Says it does not know when the evidence is weak

### 4.4 Errors and deletion
- Clear messages for unsupported, empty, oversized or unreadable files, and for an unavailable model
- Deleting a document removes its chunks

## 5. Interfaces

### 5.1 API
- `POST /documents`
- `GET /documents`
- `DELETE /documents/{id}`
- `POST /chat` (SSE)
- `GET /health`

### 5.2 Data model
`documents`: id (UUID), filename, content_hash (CHAR(64), unique), mime_type, file_size, status, error_message, created_at

`document_chunks`: id, document_id (FK, cascade delete), chunk_index, content, page_number, section_title, start_offset, end_offset, embedding (VECTOR(384)), search_vector (tsvector)

- Unique on (document_id, chunk_index)
- HNSW index on `embedding`; GIN index on `search_vector`
- All schema changes go through Alembic

## 6. Security, privacy and observability
- All services listen on `127.0.0.1` only
- No external LLM or embedding API calls; document content never leaves the Mac
- CORS restricted to the local frontend
- Secrets in `.env` (not committed); `.env.example` holds placeholders
- Log request IDs, latency and retrieval scores, not document content

## 7. Repository structure
```
personal-ai-os/
  backend/    app/{api,rag,services}, migrations, tests
  frontend/
  evaluation/
  docs/spec.md
  docker-compose.yml
  .env.example
```

## 8. Acceptance criteria

| # | Measure | Target |
|---|---|---|
| A1 | Recall@5 against hand-labelled source chunks (30 questions) | >= 80% |
| A2 | Correct "I don't know" (20 unanswerable questions) | >= 16 |
| A3 | Wrong refusals on answerable questions | <= 10% |
| A4 | Citations that point to retrieved chunks | 100% |
| A5 | Citations that support the claim (manual check) | >= 90% |
| A6 | Time to first token, model already loaded | < 7 s |
| A7 | Duplicate documents from identical files | 0 |
| A8 | Services reachable from outside the Mac, or document content sent out | None |

Also record cold start time, total response time, tokens per second and memory use.

## 9. Test plan
- Unit tests: chunking, rank fusion, citation mapping
- API tests against a real PostgreSQL: duplicate upload, malformed file, failed then retried upload, deleted document
- Evaluation script for A1 to A6
- Manual network check for A8

## 10. Milestones
1. Model runs locally with `mlx-lm`; measure memory and speed (gate: if it fails, pick another model before continuing)
2. Database and ingestion
3. Retrieval and evaluation
4. Chat API
5. Web UI

## 11. Risks and rollback
- Memory pressure: use a smaller model, set by configuration
- Poor retrieval: add a reranker (spec change)
- Rollback: each milestone is a separate local commit
- Git: nothing is pushed to a remote
