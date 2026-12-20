/// Embedding providers are pluggable: a local model, an HTTP API, or the
/// dependency-free hashing embedder below for offline use and tests.
pub trait EmbeddingProvider: Send + Sync {
    fn dim(&self) -> usize;
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Deterministic feature-hashing embedder.
///
/// Not a semantic model, but it is cheap, offline, stable, and good enough to
/// exercise the whole hybrid-retrieval pipeline in tests. Real deployments
/// swap in a model-backed provider.
#[derive(Debug, Clone, Copy)]
pub struct HashEmbedding {
    dim: usize,
}

impl HashEmbedding {
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(64) }
    }
}

impl Default for HashEmbedding {
    fn default() -> Self {
        Self::new(512)
    }
}

impl EmbeddingProvider for HashEmbedding {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0f32; self.dim];
        let lowered = text.to_lowercase();
        for token in lowered.split(|c: char| !c.is_alphanumeric()) {
            if token.is_empty() {
                continue;
            }
            add_feature(&mut v, token, 1.0);
            if token.chars().count() > 4 {
                // char trigrams give partial-word robustness
                let chars: Vec<char> = token.chars().collect();
                for w in chars.windows(3) {
                    let gram: String = w.iter().collect();
                    add_feature(&mut v, &gram, 0.5);
                }
            }
        }
        l2_normalize(&mut v);
        v
    }
}

fn add_feature(v: &mut [f32], feature: &str, weight: f32) {
    let h = fnv1a(feature.as_bytes());
    let idx = (h % v.len() as u64) as usize;
    let sign = if h >> 63 == 0 { 1.0 } else { -1.0 };
    v[idx] += sign * weight;
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in v {
            *x /= norm;
        }
    }
}

/// Cosine similarity.
///
/// Four independent accumulators per term: a single chain cannot be
/// reordered without fast-math, but lane-wise independent sums are exactly
/// what SLP vectorisation (NEON) needs. The lanes are folded in a fixed
/// order, so the result is deterministic for the same input.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = [0f32; 4];
    let mut na = [0f32; 4];
    let mut nb = [0f32; 4];
    let mut chunks_a = a.chunks_exact(4);
    let mut chunks_b = b.chunks_exact(4);
    for (x, y) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
        dot[0] += x[0] * y[0];
        dot[1] += x[1] * y[1];
        dot[2] += x[2] * y[2];
        dot[3] += x[3] * y[3];
        na[0] += x[0] * x[0];
        na[1] += x[1] * x[1];
        na[2] += x[2] * x[2];
        na[3] += x[3] * x[3];
        nb[0] += y[0] * y[0];
        nb[1] += y[1] * y[1];
        nb[2] += y[2] * y[2];
        nb[3] += y[3] * y[3];
    }
    let mut dot = dot[0] + dot[1] + dot[2] + dot[3];
    let mut na = na[0] + na[1] + na[2] + na[3];
    let mut nb = nb[0] + nb[1] + nb[2] + nb[3];
    for (x, y) in chunks_a.remainder().iter().zip(chunks_b.remainder()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

pub fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn from_blob(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similar_text_is_closer() {
        let e = HashEmbedding::default();
        let a = e.embed("astra memory system rust");
        let b = e.embed("the astra memory system is written in rust");
        let c = e.embed("banana pancake recipe");
        assert!(cosine(&a, &b) > cosine(&a, &c));
    }

    #[test]
    fn blob_roundtrip() {
        let v = vec![0.5f32, -1.25, 3.0];
        assert_eq!(from_blob(&to_blob(&v)), v);
    }
}
