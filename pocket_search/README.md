# Pocket Search Engine

A high-performance "pocket" search appliance built with Rust, Tantivy, and HNSW.

## Architecture

*   **Core**: Rust `axum` web server.
*   **Search**: Hybrid ranking using `tantivy` (BM25) and `hnsw_rs` (Vectors).
*   **Embeddings**: `candle` running `all-MiniLM-L6-v2` locally (CPU-optimized).
*   **Storage**: 
    *   Index: Disk-based mmap (Tantivy).
    *   Vectors: Binary + CBOR (HNSW).
    *   Metadata: SQLite (`meta.db`).

## Features

*   **Ingestion**: Streaming support for PDF, CSV, JSON, TXT.
*   **Ranking**: Contextual (Vector) + Exact (BM25) + Typo Tolerance.
*   **Admin**: API for Synonyms and Blacklist/Whitelist.

## How to Build & Run

### 1. Docker (Recommended)

```bash
docker build -t pocket-search .
docker run -p 3000:3000 -v $(pwd)/data:/app/data pocket-search
```

### 2. Manual

```bash
cargo run --release
```

## API Usage

### 1. Ingest Document

```bash
curl -F "file=@mydoc.pdf" http://localhost:3000/ingest
```
Response:
```json
{"status": "processing", "id": "uuid..."}
```

### 2. Search

```bash
curl "http://localhost:3000/search?q=virgilio"
```
Response:
```json
[
  {
    "chunk_id": "...",
    "score": 0.85,
    "snippet": "...",
    "source": "hybrid"
  }
]
```

### 3. Admin: Synonyms

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"term":"mobile", "expansion":"phone smartphone"}' \
  http://localhost:3000/admin/synonyms
```

### 4. Admin: Whitelist (Prevent typo correction)

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"term":"Vergilio", "kind":"whitelist"}' \
  http://localhost:3000/admin/rules
```

## Performance Notes

*   **Startup**: The first run will download the embedding model (approx 100MB) from HuggingFace. Subsequent runs use the cache.
*   **Latency**: Search should be <50ms for typical query loads. Ingestion speed depends on CPU (embedding generation is the bottleneck).
