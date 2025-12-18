use rusqlite::{params, Connection, Result};
use std::sync::{Arc, Mutex};
use serde::{Deserialize, Serialize};

#[derive(Clone)]
pub struct Db {
    conn: Arc<Mutex<Connection>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Synonym {
    pub term: String,
    pub expansion: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Rule {
    pub term: String,
    pub kind: String, // "whitelist" | "blacklist"
}

impl Db {
    pub fn new(path: &str) -> Result<Self> {
        let conn = Connection::open(path)?;
        
        conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )",
            [],
        )?;

        conn.execute(
            "CREATE TABLE IF NOT EXISTS synonyms (
                term TEXT PRIMARY KEY,
                expansion TEXT NOT NULL
            )",
            [],
        )?;

        conn.execute(
            "CREATE TABLE IF NOT EXISTS rules (
                term TEXT PRIMARY KEY,
                kind TEXT NOT NULL
            )",
            [],
        )?;

        Ok(Db {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn add_document(&self, id: &str, filename: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO documents (id, filename, status) VALUES (?1, ?2, 'pending')",
            params![id, filename],
        )?;
        Ok(())
    }

    pub fn update_document_status(&self, id: &str, status: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE documents SET status = ?2 WHERE id = ?1",
            params![id, status],
        )?;
        Ok(())
    }

    pub fn add_synonym(&self, term: &str, expansion: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO synonyms (term, expansion) VALUES (?1, ?2)",
            params![term, expansion],
        )?;
        Ok(())
    }

    pub fn get_synonyms(&self) -> Result<Vec<Synonym>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT term, expansion FROM synonyms")?;
        let rows = stmt.query_map([], |row| {
            Ok(Synonym {
                term: row.get(0)?,
                expansion: row.get(1)?,
            })
        })?;

        let mut synonyms = Vec::new();
        for synonym in rows {
            synonyms.push(synonym?);
        }
        Ok(synonyms)
    }
    
    pub fn get_synonym(&self, term: &str) -> Result<Option<String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT expansion FROM synonyms WHERE term = ?1")?;
        let mut rows = stmt.query(params![term])?;
        
        if let Some(row) = rows.next()? {
            Ok(Some(row.get(0)?))
        } else {
            Ok(None)
        }
    }

    pub fn add_rule(&self, term: &str, kind: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO rules (term, kind) VALUES (?1, ?2)",
            params![term, kind],
        )?;
        Ok(())
    }
    
    pub fn get_rules_map(&self) -> Result<std::collections::HashMap<String, String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT term, kind FROM rules")?;
        let rows = stmt.query_map([], |row| {
             Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        
        let mut map = std::collections::HashMap::new();
        for r in rows {
            let (t, k) = r?;
            map.insert(t, k);
        }
        Ok(map)
    }
}
