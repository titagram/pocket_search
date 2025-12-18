use anyhow::{Result, anyhow};
use std::path::Path;
use std::fs::File;
use std::io::Read;
use serde_json::Value;

pub const CHUNK_SIZE: usize = 512;
pub const OVERLAP: usize = 64;

#[derive(Debug)]
pub struct DocChunk {
    pub text: String,
    pub index: usize,
}

pub fn extract_text(path: &Path, mime: &str) -> Result<String> {
    match mime {
        "application/pdf" => {
            let bytes = std::fs::read(path)?;
            let text = pdf_extract::extract_text_from_mem(&bytes)?;
            Ok(text)
        },
        "text/csv" => {
            let mut rdr = csv::Reader::from_path(path)?;
            let mut text = String::new();
            for result in rdr.records() {
                let record = result?;
                for field in &record {
                    text.push_str(field);
                    text.push(' ');
                }
                text.push('\n');
            }
            Ok(text)
        },
        "application/json" => {
            let mut file = File::open(path)?;
            let mut content = String::new();
            file.read_to_string(&mut content)?;
            let v: Value = serde_json::from_str(&content)?;
            // Dump everything to string basically
            match v {
                Value::Object(_) | Value::Array(_) => Ok(serde_json::to_string_pretty(&v)?),
                _ => Ok(content)
            }
        },
        "text/plain" => {
            Ok(std::fs::read_to_string(path)?)
        },
        _ => Err(anyhow!("Unsupported mime type: {}", mime)),
    }
}

pub fn chunk_text(text: &str) -> Vec<DocChunk> {
    let mut chunks = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let len = chars.len();
    
    if len == 0 {
        return chunks;
    }

    let mut start = 0;
    let mut idx = 0;

    while start < len {
        let end = std::cmp::min(start + CHUNK_SIZE, len);
        let chunk_slice = &chars[start..end];
        let chunk_text: String = chunk_slice.iter().collect();
        
        chunks.push(DocChunk {
            text: chunk_text,
            index: idx,
        });
        
        idx += 1;
        
        if end == len {
            break;
        }
        
        start += CHUNK_SIZE - OVERLAP;
    }

    chunks
}
