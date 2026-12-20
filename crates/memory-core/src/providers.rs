//! Provider layer: every role gets its own provider, so the expensive
//! "brain" prompt never leaks into cheap memory calls.
//!
//! Anything OpenAI-compatible works out of the box: Ollama, LM Studio,
//! vLLM, llama.cpp server, OpenAI, OpenRouter, and most cloud APIs.
//! Local CLI tools can be wrapped later with a command provider.

#[cfg(feature = "http")]
use crate::embed::EmbeddingProvider;
use serde::{Deserialize, Serialize};
#[cfg(feature = "http")]
use std::time::Duration;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("http: {0}")]
    Http(String),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("provider: {0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, ProviderError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct ChatResponse {
    pub content: String,
    pub tokens_in: usize,
    pub tokens_out: usize,
}

/// One LLM role. Implementations are interchangeable: mock in tests, local
/// server at home, cloud API in production.
pub trait LlmProvider: Send + Sync {
    fn name(&self) -> &str;
    fn model(&self) -> &str;
    fn chat(&self, req: &ChatRequest) -> Result<ChatResponse>;
}

/// Voice output role, pluggable the same way.
pub trait TtsProvider: Send + Sync {
    fn name(&self) -> &str;
    fn speak(&self, text: &str) -> Result<Vec<u8>>;
}

/// Deterministic provider for tests and offline demos.
pub struct MockProvider {
    model: String,
    reply: String,
}

impl MockProvider {
    pub fn new(reply: impl Into<String>) -> Self {
        Self {
            model: "mock".into(),
            reply: reply.into(),
        }
    }
}

impl LlmProvider for MockProvider {
    fn name(&self) -> &str {
        "mock"
    }
    fn model(&self) -> &str {
        &self.model
    }
    fn chat(&self, _req: &ChatRequest) -> Result<ChatResponse> {
        let out = crate::tokens::estimate_tokens(&self.reply);
        Ok(ChatResponse {
            content: self.reply.clone(),
            tokens_in: 0,
            tokens_out: out,
        })
    }
}

/// OpenAI-compatible chat completions (`POST {base}/chat/completions`).
/// Works for both local servers and cloud APIs; only `base_url`, `model`
/// and an optional key differ.
#[cfg(feature = "http")]
pub struct OpenAiCompatProvider {
    agent: ureq::Agent,
    base_url: String,
    model: String,
    api_key: Option<String>,
    name: String,
}

#[cfg(feature = "http")]
impl OpenAiCompatProvider {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(180))
            .build();
        Self {
            agent,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            api_key,
            name: "openai-compat".into(),
        }
    }
}

#[cfg(feature = "http")]
impl LlmProvider for OpenAiCompatProvider {
    fn name(&self) -> &str {
        &self.name
    }
    fn model(&self) -> &str {
        &self.model
    }

    fn chat(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let body = serde_json::to_string(req)?;
        let url = format!("{}/chat/completions", self.base_url);
        let mut call = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            call = call.set("Authorization", &format!("Bearer {key}"));
        }
        let resp = call
            .send_string(&body)
            .map_err(|e| ProviderError::Http(e.to_string()))?;
        let text = resp
            .into_string()
            .map_err(|e| ProviderError::Http(e.to_string()))?;
        let v: serde_json::Value = serde_json::from_str(&text)?;
        let content = v["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| ProviderError::Other(format!("no choices in response: {v}")))?
            .to_string();
        Ok(ChatResponse {
            content,
            tokens_in: v["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as usize,
            tokens_out: v["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize,
        })
    }
}

/// OpenAI-compatible embeddings (`POST {base}/embeddings`).
/// Infallible by contract: on failure it warns and returns a zero vector,
/// so recall still works through BM25.
#[cfg(feature = "http")]
pub struct OpenAiEmbedding {
    agent: ureq::Agent,
    base_url: String,
    model: String,
    api_key: Option<String>,
    dim: usize,
}

#[cfg(feature = "http")]
impl OpenAiEmbedding {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
        dim: usize,
    ) -> Self {
        Self {
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(120))
                .build(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            api_key,
            dim,
        }
    }
}

#[cfg(feature = "http")]
impl EmbeddingProvider for OpenAiEmbedding {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let body = serde_json::json!({"model": self.model, "input": text}).to_string();
        let url = format!("{}/embeddings", self.base_url);
        let mut call = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json");
        if let Some(key) = &self.api_key {
            call = call.set("Authorization", &format!("Bearer {key}"));
        }
        let result = call.send_string(&body).map_err(|e| e.to_string());
        let parsed = result
            .and_then(|resp| resp.into_string().map_err(|e| e.to_string()))
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).map_err(|e| e.to_string()))
            .and_then(|v| {
                v["data"][0]["embedding"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_f64().map(|f| f as f32))
                            .collect::<Vec<f32>>()
                    })
                    .filter(|e| !e.is_empty())
                    .ok_or_else(|| format!("no embedding in response: {v}"))
            });
        match parsed {
            Ok(v) if v.len() == self.dim => v,
            Ok(v) => {
                eprintln!(
                    "warning: embedding dim {} != expected {}, truncating/padding",
                    v.len(),
                    self.dim
                );
                let mut out = vec![0f32; self.dim];
                for (i, x) in v.into_iter().take(self.dim).enumerate() {
                    out[i] = x;
                }
                out
            }
            Err(e) => {
                eprintln!("warning: embeddings unavailable ({e}); falling back to zero vector");
                vec![0f32; self.dim]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_provider_is_deterministic() {
        let p = MockProvider::new("привет");
        let r = p
            .chat(&ChatRequest {
                model: "mock".into(),
                messages: vec![ChatMessage::user("hi")],
                temperature: None,
                max_tokens: None,
            })
            .unwrap();
        assert_eq!(r.content, "привет");
        assert!(r.tokens_out > 0);
    }

    #[cfg(feature = "http")]
    #[test]
    fn openai_compat_request_shape() {
        // no network here: just make sure construction and naming are sane
        let p = OpenAiCompatProvider::new("http://localhost:11434/v1/", "llama3", None);
        assert_eq!(p.model(), "llama3");
        assert_eq!(p.name(), "openai-compat");
    }
}
