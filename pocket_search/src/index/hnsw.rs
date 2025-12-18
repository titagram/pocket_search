use hnsw_rs::prelude::*;

use std::sync::{Arc, RwLock};

use std::collections::HashMap;
use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::path::Path;
use std::fs::File;
use std::io::BufReader;
use hnsw_rs::hnswio::HnswIo;
use std::path::PathBuf;




// We map usize (internal HNSW id) -> String (our Chunk ID)
#[derive(Serialize, Deserialize)]
pub struct VectorIndexData {
    pub id_map: HashMap<usize, String>,
    pub next_id: usize,
}

pub struct VectorIndex {
    // Using 'static lifetime for HNSW to avoid complex lifetime management in this struct. 
    // This implies we own the data or it's static. 
    // If hnsw_rs requires a lifetime for the allocator/data, we might need to adjust.
    // However, usually Hnsw<'a, T, D> refers to the data storage lifetime.
    // If we want it to own data, we might need a specific configuration.
    // For now, let's try 'static or verify what 'a refers to. 
    // Hnsw<'a, T, D> usually means it holds references to data?
    // Actually, looking at docs, Hnsw owns its layers.
    // Let's use 'static as a placeholder if accepted, or perform proper lifetime bubbling.
    // For simplicity given the scope:
    pub hnsw: Arc<RwLock<Hnsw<'static, f32, DistCosine>>>,
    pub data: Arc<RwLock<VectorIndexData>>,
    pub path: String,
}

impl VectorIndex {
    pub fn new(path: &str) -> Result<Self> {
        let hnsw_path = format!("{}/hnsw.bin", path);
        let data_path = format!("{}/hnsw_data.cbor", path);
        
        let (hnsw, data) = if Path::new(&hnsw_path).exists() {
            println!("Loading HNSW index from {}", hnsw_path);
            println!("Loading HNSW index from {}", hnsw_path);
            println!("Loading HNSW index from {}", hnsw_path);
            println!("Loading HNSW index from {}", hnsw_path);
            let hnswio = Box::new(HnswIo::new(PathBuf::from(path), "hnsw".to_string()));
            let hnswio: &'static mut HnswIo = Box::leak(hnswio);
            let hnsw: Hnsw<f32, DistCosine> = hnswio.load_hnsw().unwrap(); 
 
 
             
             let file_data = File::open(&data_path)?;
             let data: VectorIndexData = serde_cbor::from_reader(file_data)?;
             (hnsw, data)



        } else {
            std::fs::create_dir_all(path)?;
            let hnsw = Hnsw::new(
                16, // max_nb_connection
                100_000, // max_elements
                16, // max_layer
                100, // ef_construction
                DistCosine,
            );
            (hnsw, VectorIndexData {
                id_map: HashMap::new(),
                next_id: 0,
            })
        };

        Ok(Self {
            hnsw: Arc::new(RwLock::new(hnsw)),
            data: Arc::new(RwLock::new(data)),
            path: path.to_string(),
        })
    }

    pub fn add(&self, embedding: &[f32], chunk_id: &String) -> Result<()> {
        let mut data = self.data.write().unwrap();
        let mut hnsw = self.hnsw.write().unwrap();
        
        let internal_id = data.next_id;
        hnsw.insert((&embedding.to_vec(), internal_id));

        
        data.id_map.insert(internal_id, chunk_id.clone());
        data.next_id += 1;
        
        Ok(())
    }

    pub fn search(&self, embedding: &[f32], k: usize) -> Result<Vec<(String, f32)>> {
        let hnsw = self.hnsw.read().unwrap();
        let data = self.data.read().unwrap();
        
        // ef_search = k * 2 usually good
        let results = hnsw.search(embedding, k, k * 2); 
        
        let mut output = Vec::new();
        for res in results {
            if let Some(real_id) = data.id_map.get(&res.d_id) {
                // HNSW returns distance. For cosine, smaller is better? 
                // DistCosine in hnsw_rs: 1.0 - cosine_similarity. So lower is better match.
                // We want a score where higher is better for ranking combination.
                // Score = 1.0 - distance (approx)
                let score = 1.0 - res.distance; 
                output.push((real_id.clone(), score));
            }
        }
        
        Ok(output)
    }

    pub fn save(&self) -> Result<()> {
        let hnsw_path = format!("{}/hnsw.bin", self.path);
        let data_path = format!("{}/hnsw_data.cbor", self.path);
        
        let hnsw = self.hnsw.read().unwrap();
        hnsw.file_dump(&hnsw_path)?;




 
        
        let data = self.data.read().unwrap();
        let file_data = File::create(data_path)?;
        serde_cbor::to_writer(file_data, &*data)?;


        
        Ok(())
    }
}
