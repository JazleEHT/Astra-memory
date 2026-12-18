//! Voice identity: who is speaking.
//!
//! Pipeline: VAD -> STT -> speaker embedding -> match against enrolled
//! voice profiles.
//!
//! Voice embeddings are biometric data. They are kept out of the normal
//! memory tables, never enter stream-visible context, and are only used by
//! explicit identification calls. Raw audio is not stored by default.

use crate::embed::cosine;

/// Splits raw 16 kHz mono PCM into speech segments (in samples).
pub trait VadProvider: Send + Sync {
    fn name(&self) -> &str;
    fn segments(&self, pcm16k: &[i16]) -> Vec<(usize, usize)>;
}

/// Speech-to-text (Whisper, Zipformer, Vosk...).
pub trait SttProvider: Send + Sync {
    fn name(&self) -> &str;
    fn transcribe(&self, pcm16k: &[i16]) -> Result<String, String>;
}

/// Speaker embedding model (ECAPA-TDNN, WeSpeaker, ...).
pub trait SpeakerEmbeddingProvider: Send + Sync {
    fn name(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed(&self, pcm16k: &[i16]) -> Result<Vec<f32>, String>;
}

/// Best match above the threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceMatch {
    pub subject: String,
    pub score: f32,
}

/// Conservative default for cosine similarity between speaker embeddings.
pub const DEFAULT_THRESHOLD: f32 = 0.75;

/// Identify `embedding` against enrolled profiles of one model.
/// Returns the best subject if its score reaches `threshold`.
pub fn best_match<'a, I>(embedding: &[f32], enrolled: I, threshold: f32) -> Option<VoiceMatch>
where
    I: IntoIterator<Item = (&'a str, &'a [f32])>,
{
    let mut best: Option<VoiceMatch> = None;
    for (subject, stored) in enrolled {
        if stored.len() != embedding.len() {
            continue;
        }
        let score = cosine(stored, embedding);
        if best.as_ref().map_or(true, |m| score > m.score) {
            best = Some(VoiceMatch {
                subject: subject.to_string(),
                score,
            });
        }
    }
    best.filter(|m| m.score >= threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_closest_and_rejects_unknown() {
        let ivan = [1.0f32, 0.0, 0.0];
        let maria = [0.0f32, 1.0, 0.0];
        let enrolled = [("ivan", ivan.as_slice()), ("maria", maria.as_slice())];
        let m = best_match(&[0.9, 0.1, 0.0], enrolled, 0.75).unwrap();
        assert_eq!(m.subject, "ivan");
        assert!(best_match(&[0.0, 0.0, 1.0], enrolled, 0.75).is_none());
    }
}
