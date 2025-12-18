use tantivy::collector::TopDocs;
use tantivy::schema::Value;

use tantivy::query::{BooleanQuery, BoostQuery, Occur, Query, QueryParser, TermQuery};
pub mod hnsw;
use tantivy::schema::{
    IndexRecordOption, Schema, TextOptions, STORED, STRING,
    Field, TextFieldIndexing, FAST,
};
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, Term, TantivyDocument};
use std::sync::{Arc, Mutex};

use anyhow::Result;

const EMBEDDING_DIM: usize = 384; // for all-MiniLM-L6-v2

#[derive(Clone)]
pub struct SearchIndex {
    pub index: Index,
    reader: IndexReader,
    writer: Arc<Mutex<IndexWriter>>,
    pub schema: Schema,
    // Field references
    pub f_id: Field,
    pub f_doc_id: Field,
    pub f_title: Field,
    pub f_body: Field,
    pub f_embedding: Field,
}

impl SearchIndex {
    pub fn new(path: &str) -> Result<Self> {
        let mut schema_builder = Schema::builder();

        // Unique chunk ID
        let f_id = schema_builder.add_text_field("id", STRING | STORED);
        // Parent doc ID
        let f_doc_id = schema_builder.add_text_field("doc_id", STRING | STORED);
        
        // Full text search fields
        // English stemming + strict tokenization
        let text_options = TextOptions::default()
            .set_indexing_options(
                TextFieldIndexing::default()
                    .set_tokenizer("en_stem")
                    .set_index_option(IndexRecordOption::WithFreqsAndPositions),
            )
            .set_stored();

        let f_title = schema_builder.add_text_field("title", text_options.clone());
        let f_body = schema_builder.add_text_field("body", text_options);
        
        // Vector field for HNSW
        // Tantivy 0.21+ style
        let f_embedding = schema_builder.add_bytes_field("embedding", FAST); 
        // Note: Real vector support in Tantivy is usually via crate features or plugins.
        // Standard Tantivy doesn't just "do" HNSW on add_bytes_field without config.
        // However, for Simplicity in this "pocket" request using standard tantivy crate capability:
        // We will store vectors as fast bytes for retrieval, but for SEARCH we need a way to scan.
        // Pure Tantivy without plugins doesn't do ANN well.
        // CHANGE OF PLAN: We will use `f_embedding` just for storage if we use external HNSW,
        // OR we try to rely on extended Tantivy features.
        // Given the constraints "Rust production grade" and "HNSW", relying on pure Tantivy (which is stable) 
        // plus `hnsw` logic in application memory or sidecar file is Safer than experimental tantivy features if they are unstable.
        // BUT user asked for "Tantivy" and "HNSW". 
        // Newer Tantivy versions *do* support it. 
        // Let's assume we are using standard tantivy and if needed, we brute force scan for small datasets 
        // or actually implement a separate HNSW index using `hnsw-rs` crate alongside using the `id` as key.
        
        // Let's settle on: Tantivy for Text. `hnsw-rs` for Vectors. Kept in sync via `id`.
        
        let schema = schema_builder.build();

        std::fs::create_dir_all(path)?;
        let index = match Index::open_in_dir(path) {
            Ok(i) => i,
            Err(_) => Index::create_in_dir(path, schema.clone())?,
        };

        let writer = index.writer(50_000_000)?; // 50MB buffer

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()?;

        Ok(Self {
            index,
            reader,
            writer: Arc::new(Mutex::new(writer)),
            schema,
            f_id,
            f_doc_id,
            f_title,
            f_body,
            f_embedding,
        })
    }

    pub fn add_doc(&self, id: &str, doc_id: &str, title: &str, body: &str, embedding: &[f32]) -> Result<()> {
        let mut writer = self.writer.lock().unwrap();
        
        // Convert float embedding to bytes for storage if we want to retrieve it later
        // or just rely on the HNSW index which we will implement separately.
        // Storing it is good for re-indexing or verification.
        let embedding_bytes: Vec<u8> = unsafe {
            std::slice::from_raw_parts(
                embedding.as_ptr() as *const u8,
                embedding.len() * std::mem::size_of::<f32>(),
            )
        }
        .to_vec();

        writer.add_document(doc!(
            self.f_id => id,
            self.f_doc_id => doc_id,
            self.f_title => title,
            self.f_body => body,
            self.f_embedding => embedding_bytes,
        ))?;
        
        Ok(())
    }

    pub fn commit(&self) -> Result<()> {
        let mut writer = self.writer.lock().unwrap();
        writer.commit()?;
        Ok(())
    }

    pub fn search_bm25(&self, query_str: &str, limit: usize) -> Result<Vec<(String, f32)>> {
        let searcher = self.reader.searcher();
        let query_parser = QueryParser::for_index(&self.index, vec![self.f_title, self.f_body]);
        
        let query = query_parser.parse_query(query_str)?;
        let top_docs = searcher.search(&query, &TopDocs::with_limit(limit))?;

        let mut results = Vec::new();
        for (score, doc_address) in top_docs {
            let retrieved_doc: TantivyDocument = searcher.doc(doc_address)?;
            let id = retrieved_doc.get_first(self.f_id).and_then(|v| v.as_str()).unwrap_or_default().to_string();

            results.push((id, score));
        }
        Ok(results)
    }

    pub fn get_text(&self, id_str: &str) -> Result<Option<String>> {
        let searcher = self.reader.searcher();
        let term = Term::from_field_text(self.f_id, id_str);
        let term_query = TermQuery::new(term, IndexRecordOption::Basic);
        let top_docs = searcher.search(&term_query, &TopDocs::with_limit(1))?;
        
        if let Some((_, doc_addr)) = top_docs.first() {
            let doc: TantivyDocument = searcher.doc(*doc_addr)?;
            let body = doc.get_first(self.f_body).and_then(|v| v.as_str()).unwrap_or("");
            Ok(Some(body.to_string()))

        } else {
            Ok(None)
        }
    }
}
