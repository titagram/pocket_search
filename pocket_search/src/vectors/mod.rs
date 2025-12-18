use anyhow::Result;
use candle_core::{Device, Tensor, DType};

use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::Tokenizer;

pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

impl Embedder {
    pub fn new() -> Result<Self> {
        let device = Device::Cpu;
        
        // Use a persistent model folder if possible, or default to cache
        // Explicitly set HF_ENDPOINT to ensure proper URL resolution in hf-hub
        std::env::set_var("HF_ENDPOINT", "https://huggingface.co");
        
        let api = Api::new()?;
        let repo = api.repo(Repo::new("sentence-transformers/all-MiniLM-L6-v2".to_string(), RepoType::Model));
        
        let config_filename = repo.get("config.json")?;
        let tokenizer_filename = repo.get("tokenizer.json")?;
        let weights_filename = repo.get("model.safetensors")?;



        let config: Config = serde_json::from_str(&std::fs::read_to_string(config_filename)?)?;
        let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(|e| anyhow::anyhow!(e))?;
        
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_filename], DType::F32, &device)? };

        let model = BertModel::load(vb, &config)?;

        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!(e))?;
        let token_ids = Tensor::new(tokens.get_ids(), &self.device)?.unsqueeze(0)?;
        let token_type_ids = Tensor::new(tokens.get_type_ids(), &self.device)?.unsqueeze(0)?;

        let embeddings = self.model.forward(&token_ids, &token_type_ids, None)?;
        
        // Mean pooling: take average of all tokens
        let (_b, seq_len, _hidden) = embeddings.dims3()?;
        let sum = embeddings.sum(1)?;
        let mean_pooled = (sum / (seq_len as f64))?;
        
        // Normalize
        let mean_pooled = normalize_l2(&mean_pooled)?;
        
        let vec = mean_pooled.squeeze(0)?.to_vec1::<f32>()?;
        Ok(vec)
    }
}

fn normalize_l2(v: &Tensor) -> Result<Tensor> {
    let sq_sum = v.sqr()?.sum_keepdim(1)?;
    let norm = sq_sum.sqrt()?;
    Ok((v.broadcast_div(&norm))?)
}
