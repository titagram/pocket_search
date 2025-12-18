use axum::{
    extract::{Multipart, State, Query, DefaultBodyLimit},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::{net::SocketAddr, sync::Arc};
use tokio::fs;
use uuid::Uuid;

mod index;
mod ingest;
mod storage;
mod vectors;

use crate::index::{SearchIndex, hnsw::VectorIndex};
use crate::storage::Db;
use crate::vectors::Embedder;

#[derive(Clone)]
struct AppState {
    db: Db,
    index: SearchIndex,
    vectors: Arc<VectorIndex>,
    embedder: Arc<Embedder>,
    data_dir: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    // Config
    let data_dir = std::env::var("DATA_DIR").unwrap_or_else(|_| "./data".to_string());
    fs::create_dir_all(&data_dir).await?;
    let upload_dir = format!("{}/uploads", data_dir);
    fs::create_dir_all(&upload_dir).await?;

    println!("Initializing engine components...");
    
    // Components
    let db = Db::new(&format!("{}/meta.db", data_dir))?;
    let index = SearchIndex::new(&format!("{}/tantivy_index", data_dir))?;
    let vectors = VectorIndex::new(&format!("{}/vector_index", data_dir))?;
    let embedder = Embedder::new()?; // This downloads model on first run

    let state = AppState {
        db,
        index,
        vectors: Arc::new(vectors),
        embedder: Arc::new(embedder),
        data_dir: data_dir.clone(),
    };

    println!("Engine ready at http://0.0.0.0:3000");

    let app = Router::new()
        .route("/health", get(health))
        .route("/ingest", post(ingest_handler))
        .route("/search", get(search_handler))
        .route("/admin/rules", post(add_rule))
        .route("/admin/synonyms", post(add_synonym))
        .layer(DefaultBodyLimit::max(50 * 1024 * 1024)) // 50MB limit
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:3000").await?;
    axum::serve(listener, app).await?;

    Ok(())
}

async fn health() -> &'static str {
    "OK"
}

// --- Ingest ---

async fn ingest_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    
    let mut doc_id = String::new();
    let mut saved_path = String::new();
    let mut mime = "text/plain".to_string();

    while let Some(field) = multipart.next_field().await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))? {
        let name = field.name().unwrap_or("").to_string();
        
        if name == "file" {
            let filename = field.file_name().unwrap_or("unknown").to_string();
            let content_type = field.content_type().unwrap_or("text/plain").to_string();
            mime = content_type.clone();
            
            let id = Uuid::new_v4().to_string();
            doc_id = id.clone();
            
            let data = field.bytes().await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let path = format!("{}/uploads/{}", state.data_dir, id);
            fs::write(&path, data).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            saved_path = path;
            
            state.db.add_document(&id, &filename).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        }
    }

    if doc_id.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "No file provided".to_string()));
    }

    // Process Async (in real app, use queue. Here we just spawn)
    let s = state.clone();
    let d_id = doc_id.clone();
    let path = saved_path.clone();
    let m = mime.clone();
    
    tokio::task::spawn_blocking(move || {
        if let Err(e) = process_document(&s, &d_id, &path, &m) {
            eprintln!("Error processing {}: {}", d_id, e);
            let _ = s.db.update_document_status(&d_id, "failed");
        } else {
            let _ = s.db.update_document_status(&d_id, "indexed");
        }
    });

    Ok(Json(serde_json::json!({ "status": "processing", "id": doc_id })))
}

fn process_document(state: &AppState, doc_id: &str, path: &str, mime: &str) -> anyhow::Result<()> {
    // 1. Extract
    let text = ingest::extract_text(std::path::Path::new(path), mime)?;
    
    // 2. Chunk
    let chunks = ingest::chunk_text(&text);
    
    // 3. Index each chunk
    for chunk in chunks {
        let chunk_id = format!("{}#{}", doc_id, chunk.index);
        
        // 4. Embed
        let embedding = state.embedder.embed(&chunk.text)?;
        
        // 5. Add to HNSW
        state.vectors.add(&embedding, &chunk_id)?;
        
        // 6. Add to Tantivy
        state.index.add_doc(&chunk_id, doc_id, "Untitled", &chunk.text, &embedding)?;
    }
    
    state.index.commit()?;
    state.vectors.save()?;
    
    Ok(())
}

// --- Search ---

#[derive(Deserialize)]
struct SearchParams {
    q: String,
}

#[derive(Serialize)]
struct SearchResult {
    chunk_id: String,
    score: f32,
    snippet: String,
    source: String, // "bm25", "vector", "hybrid"
}

async fn search_handler(
    State(state): State<AppState>,
    Query(params): Query<SearchParams>,
) -> Result<Json<Vec<SearchResult>>, (StatusCode, String)> {
    
    let query = params.q.trim();
    if query.is_empty() {
         return Ok(Json(vec![]));
    }
    
    // Check Synonyms/Rules
    // Simple expansion: "car" -> "car auto"
    // Whitelist check could be here (to prevent spell correction, but Tantivy handles fuzzy natively)
    
    let mut final_query = query.to_string();
    
    // Expand synonyms
    // (Simplistic approach: replace if exact match)
    if let Ok(Some(expansion)) = state.db.get_synonym(query) {
       final_query = format!("{} {}", query, expansion); 
    }
    
    // 1. Vector Search
    let mut vector_results = Vec::new();
    if let Ok(emb) = state.embedder.embed(&final_query) {
        if let Ok(res) = state.vectors.search(&emb, 10) {
            vector_results = res;
        }
    }
    
    // 2. BM25 Search
    // Use Typo tolerance via Fuzzy Query logic in Tantivy (e.g. "term~1")
    // If strict whitelist, we might skip fuzzy.
    let rules = state.db.get_rules_map().unwrap_or_default();
    let is_whitelisted = rules.get(query).map(|k| k == "whitelist").unwrap_or(false);
    
    let bm25_query = if is_whitelisted {
        final_query.clone() // Exact
    } else {
         // Apply fuzzy to each word? 
         // For now, let's just use the raw query. Tantivy QueryParser doesn't auto-fuzzy unless specified.
         // We can append ~1 to words.
         final_query
            .split_whitespace()
            .map(|w| format!("{}~1", w)) // 1 edit distance
            .collect::<Vec<_>>()
            .join(" ")
    };
    
    let bm25_results = state.index.search_bm25(&bm25_query, 10)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // 3. Merge (RRF - Reciprocal Rank Fusion)
    // Score = 1 / (k + rank)
    let k = 60.0;
    use std::collections::HashMap;
    let mut scores = HashMap::new();
    
    for (rank, (id, _)) in bm25_results.iter().enumerate() {
        let s = scores.entry(id.clone()).or_insert(0.0);
        *s += 1.0 / (k + rank as f32);
    }
    
    for (rank, (id, _)) in vector_results.iter().enumerate() {
        let s = scores.entry(id.clone()).or_insert(0.0);
        *s += 1.0 / (k + rank as f32);
    }
    
    let mut merged: Vec<_> = scores.into_iter().collect();
    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    
    let top_results: Vec<SearchResult> = merged.into_iter().take(10).map(|(id, score)| {
        let text = state.index.get_text(&id).unwrap_or(None).unwrap_or("".to_string());
        // Snippet (simple truncation)
        let snippet = text.chars().take(200).collect::<String>();
        SearchResult {
            chunk_id: id,
            score,
            snippet,
            source: "hybrid".to_string()
        }
    }).collect();

    Ok(Json(top_results))
}

// --- Admin ---

#[derive(Deserialize)]
struct RuleReq { term: String, kind: String }
#[derive(Deserialize)]
struct SynReq { term: String, expansion: String }

async fn add_rule(State(state): State<AppState>, Json(req): Json<RuleReq>) -> StatusCode {
    if state.db.add_rule(&req.term, &req.kind).is_ok() { StatusCode::OK } else { StatusCode::INTERNAL_SERVER_ERROR }
}

async fn add_synonym(State(state): State<AppState>, Json(req): Json<SynReq>) -> StatusCode {
    if state.db.add_synonym(&req.term, &req.expansion).is_ok() { StatusCode::OK } else { StatusCode::INTERNAL_SERVER_ERROR }
}
