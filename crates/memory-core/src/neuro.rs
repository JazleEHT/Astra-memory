//! Neurobiologically grounded primitives.
//!
//! - [`Sdr`]: sparse distributed representations (Kanerva) - sparse codes whose
//!   overlap measures similarity, the substrate for pattern separation.
//! - [`bind`] / [`unbind`]: holographic reduced representations (Plate) -
//!   structure (role -> filler) encoded in vectors, not text.
//! - [`hopfield_recall`]: modern Hopfield attractor (= softmax attention,
//!   Ramsauer et al.) - pattern completion: a noisy cue settles into the basin
//!   of the nearest stored memory.
//!
//! These are pure, dependency-free building blocks; the store integration comes
//! in the next phase (see docs/neuro-memory-design.md).

/// Sparse distributed representation: `n_bits` bits, a small fraction active.
#[derive(Debug, Clone, PartialEq)]
pub struct Sdr {
    bits: Vec<u64>,
    n_bits: usize,
    active: usize,
}

impl Sdr {
    pub fn new(n_bits: usize) -> Self {
        Self {
            bits: vec![0; n_bits.div_ceil(64)],
            n_bits,
            active: 0,
        }
    }

    /// k-WTA: the top-`k` coordinates of a dense vector become active,
    /// where `k = n * sparsity`. This is the sparse-coding step; actual
    /// pattern separation (decorrelating similar inputs) additionally needs
    /// expansion + competitive learning, planned for P1.
    pub fn from_dense(v: &[f32], sparsity: f32) -> Self {
        let n = v.len();
        let k = ((n as f32 * sparsity.clamp(0.001, 1.0)).round() as usize).max(1);
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by(|&a, &b| {
            v[b].partial_cmp(&v[a]).unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(k);
        let mut sdr = Sdr::new(n);
        for i in idx {
            sdr.set(i);
        }
        sdr
    }

    pub fn n_bits(&self) -> usize {
        self.n_bits
    }

    pub fn active(&self) -> usize {
        self.active
    }

    pub fn is_set(&self, i: usize) -> bool {
        i < self.n_bits && self.bits[i / 64] & (1u64 << (i % 64)) != 0
    }

    pub fn set(&mut self, i: usize) {
        if i < self.n_bits {
            let (word, bit) = (i / 64, i % 64);
            if self.bits[word] & (1u64 << bit) == 0 {
                self.bits[word] |= 1u64 << bit;
                self.active += 1;
            }
        }
    }

    /// Shared active bits: the similarity of two codes.
    pub fn overlap(&self, other: &Self) -> usize {
        self.bits
            .iter()
            .zip(other.bits.iter())
            .map(|(a, b)| (a & b).count_ones() as usize)
            .sum()
    }

    pub fn union(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (w, b) in out.bits.iter_mut().zip(other.bits.iter()) {
            *w |= b;
        }
        out.recount();
        out
    }

    pub fn intersection(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (w, b) in out.bits.iter_mut().zip(other.bits.iter()) {
            *w &= b;
        }
        out.recount();
        out
    }

    fn recount(&mut self) {
        self.active = self.bits.iter().map(|w| w.count_ones() as usize).sum();
    }
}

/// L2-normalize in place.
pub fn normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in v {
            *x /= norm;
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut na, mut nb) = (0f32, 0f32);
    for (x, y) in a.iter().zip(b.iter()) {
        na += x * x;
        nb += y * y;
    }
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        return 0.0;
    }
    dot(a, b) / (na.sqrt() * nb.sqrt())
}

/// Modern Hopfield update: `x <- sum_i softmax(beta * <p_i, x>) p_i`.
///
/// Iterating it performs pattern completion - a noisy cue is pulled into the
/// attractor of the nearest stored pattern.
pub fn hopfield_recall(cue: &[f32], patterns: &[Vec<f32>], steps: usize, beta: f32) -> Vec<f32> {
    let mut x = cue.to_vec();
    normalize(&mut x);
    for _ in 0..steps.max(1) {
        let scores: Vec<f32> = patterns.iter().map(|p| dot(p, &x) * beta).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum::<f32>().max(f32::EPSILON);
        let mut next = vec![0.0f32; x.len()];
        for (p, w) in patterns.iter().zip(exps.iter()) {
            let w = w / sum;
            for (n, pv) in next.iter_mut().zip(p.iter()) {
                *n += w * pv;
            }
        }
        normalize(&mut next);
        x = next;
    }
    x
}

/// Circular convolution: binds two vectors into a composite.
pub fn bind(a: &[f32], b: &[f32]) -> Vec<f32> {
    let n = a.len().min(b.len());
    let mut out = vec![0f32; n];
    for i in 0..n {
        if a[i] == 0.0 {
            continue;
        }
        for j in 0..n {
            out[(i + j) % n] += a[i] * b[j];
        }
    }
    normalize(&mut out);
    out
}

/// Circular correlation: the approximate inverse of [`bind`].
pub fn unbind(composite: &[f32], key: &[f32]) -> Vec<f32> {
    let n = composite.len().min(key.len());
    let mut out = vec![0f32; n];
    for i in 0..n {
        let c = composite[i];
        if c == 0.0 {
            continue;
        }
        for k in 0..n {
            out[k] += c * key[(i + n - k) % n];
        }
    }
    normalize(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random vector in [-1, 1), no dependencies.
    fn rng_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    fn perturbed(v: &[f32], amount: f32) -> Vec<f32> {
        v.iter()
            .enumerate()
            .map(|(i, x)| x + if i % 2 == 0 { amount } else { -amount })
            .collect()
    }

    #[test]
    fn sdr_overlap_tracks_similarity() {
        let base = rng_vec(1024, 42);
        let near = perturbed(&base, 0.05);
        let far = rng_vec(1024, 43);
        let code = |v: &[f32]| Sdr::from_dense(v, 0.02);
        let (sb, sn, sf) = (code(&base), code(&near), code(&far));
        assert_eq!(sb.active(), 20);
        assert!(sb.overlap(&sn) > sb.overlap(&sf));
        assert!(sb.overlap(&sf) <= 3, "unexpected overlap with unrelated code");
    }

    #[test]
    fn sdr_set_operations() {
        let mut a = Sdr::new(128);
        let mut b = Sdr::new(128);
        a.set(1);
        a.set(70);
        b.set(70);
        b.set(100);
        assert_eq!(a.overlap(&b), 1);
        assert_eq!(a.union(&b).active(), 3);
        assert_eq!(a.intersection(&b).active(), 1);
    }

    #[test]
    fn attractor_completes_noisy_cue() {
        let patterns: Vec<Vec<f32>> = (1..=3)
            .map(|seed| {
                let mut p = rng_vec(256, seed);
                normalize(&mut p);
                p
            })
            .collect();
        let target = patterns[1].clone();
        let cue = perturbed(&target, 0.3);
        // cue is far from clean, attractor should snap back
        assert!(cosine(&cue, &target) < 0.9);
        let recalled = hopfield_recall(&cue, &patterns, 8, 12.0);
        let sim = cosine(&recalled, &target);
        assert!(sim > 0.9, "sim={sim}");
    }

    #[test]
    fn hrr_roundtrip_recovers_value() {
        let n = 512;
        let key = rng_vec(n, 7);
        let value = rng_vec(n, 9);
        let composite = bind(&key, &value);
        let recovered = unbind(&composite, &key);
        let sim = cosine(&recovered, &value);
        assert!(sim > 0.5, "sim={sim}");
    }

    #[test]
    fn hrr_binds_multiple_pairs_with_noise() {
        // structure: role -> filler, two pairs superposed
        let n = 1024;
        let (r1, r2) = (rng_vec(n, 1), rng_vec(n, 2));
        let (f1, f2) = (rng_vec(n, 3), rng_vec(n, 4));
        let memory: Vec<f32> = bind(&r1, &f1)
            .iter()
            .zip(bind(&r2, &f2).iter())
            .map(|(a, b)| a + b)
            .collect();
        let recovered = unbind(&memory, &r1);
        assert!(cosine(&recovered, &f1) > cosine(&recovered, &f2));
    }
}
