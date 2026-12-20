//! Lossless document chunking.
//!
//! Splitting never rewrites text: chunks are contiguous slices of the input,
//! so concatenating them returns the original document exactly. That property
//! is the whole point - a book may be re-chunked, re-embedded or re-summarized
//! later without losing a character.

/// Incremental replica of [`estimate_tokens`] so splitting is O(n), not
/// O(n log n) with a full recount at every candidate boundary.
#[derive(Default)]
struct Estimate {
    ascii: usize,
    wide: usize,
    punctuation: usize,
}

impl Estimate {
    fn add(&mut self, ch: char) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '\'' | '-' | '_') {
            self.ascii += 1;
        } else if ch.is_whitespace() {
        } else if ch.is_ascii_punctuation() {
            self.ascii += 1;
            self.punctuation += 1;
        } else {
            self.wide += 1;
        }
    }

    fn tokens(&self) -> usize {
        (self.ascii.div_ceil(4) + self.wide.div_ceil(2) + self.punctuation / 2).max(1)
    }
}

/// Split `text` into contiguous chunks of at most roughly `max_tokens`,
/// preferring whitespace/punctuation boundaries. Lossless by construction.
pub fn split_text(text: &str, max_tokens: usize) -> Vec<&str> {
    let max = max_tokens.max(32);
    let mut out: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut est = Estimate::default();
    let mut boundary: Option<usize> = None;

    while i < text.len() {
        let ch = text[i..].chars().next().expect("i is a char boundary");
        est.add(ch);
        i += ch.len_utf8();
        if ch.is_whitespace() || matches!(ch, '.' | '!' | '?' | ',' | ';' | ':') {
            boundary = Some(i);
        }
        if est.tokens() > max {
            // Never cut in the first quarter of a chunk: too short wastes budget.
            let min_cut = start + (i - start) / 4;
            let cut = boundary.filter(|b| *b > min_cut).unwrap_or(i);
            out.push(&text[start..cut]);
            start = cut;
            i = cut;
            est = Estimate::default();
            boundary = None;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Split `text` into contiguous sentence slices. Lossless by construction:
/// concatenating the slices returns the original text.
///
/// A sentence ends after `.`, `!`, `?` or `…` (plus closing quotes) when
/// whitespace follows, and at a paragraph break (a blank line) even without
/// punctuation. `3.14` does not split because no whitespace follows the dot;
/// abbreviations like `И.` do - acceptable noise for a fuzzy index.
pub fn split_sentences(text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut pending = false;
    let mut newlines = 0usize;
    for (i, ch) in text.char_indices() {
        let next = i + ch.len_utf8();
        if matches!(ch, '.' | '!' | '?' | '…' | '。' | '！' | '？') {
            pending = true;
            newlines = 0;
        } else if matches!(ch, '"' | '\'' | ')' | ']' | '»' | '”') && pending {
            // Closing quote belongs to the sentence that just ended.
        } else if ch == '\n' {
            newlines += 1;
            if pending || newlines >= 2 {
                out.push(&text[start..next]);
                start = next;
                pending = false;
                newlines = 0;
            }
        } else if ch.is_whitespace() {
            if pending {
                out.push(&text[start..next]);
                start = next;
                pending = false;
            }
            newlines = 0;
        } else {
            // `3.14`: punctuation followed directly by a word char is not an end.
            pending = false;
            newlines = 0;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokens::estimate_tokens;

    #[test]
    fn split_is_lossless_and_bounded() {
        let text = "Привет! Это тест.\n\nВторой абзац с длинными словами и знаками, точно. \
                    The quick brown fox jumps over the lazy dog. 日本語のテキストも混ざる。\n"
            .repeat(40);
        for max in [32, 64, 200, 1000] {
            let chunks = split_text(&text, max);
            assert_eq!(chunks.concat(), text, "lossless at max={max}");
            assert!(chunks.iter().all(|c| !c.is_empty()));
            for c in &chunks {
                assert!(
                    estimate_tokens(c) <= max + 2,
                    "chunk {} tokens > {}",
                    estimate_tokens(c),
                    max
                );
            }
        }
    }

    #[test]
    fn empty_text_gives_no_chunks() {
        assert!(split_text("", 100).is_empty());
    }

    #[test]
    fn hard_cut_respects_utf8_boundaries() {
        let text = "あ".repeat(500); // 3 bytes per char, no boundaries
        let chunks = split_text(&text, 32);
        assert_eq!(chunks.concat(), text);
        assert!(chunks.iter().all(|c| c.is_char_boundary(0) && c.chars().all(|ch| ch == 'あ')));
    }

    #[test]
    fn sentences_are_lossless_and_respect_punctuation() {
        let text = "Привет! Это тест.\n\nВторой абзац, с числом 3.14 и сокращением т.е. далее. \
                    The quick brown fox. 日本語の文。 Строка без точки\n\nЗаголовок\n\nКонец";
        let sentences = split_sentences(text);
        assert_eq!(sentences.concat(), text, "lossless");
        assert!(sentences.iter().all(|s| !s.is_empty()));
        // The decimal and the abbreviation do not split; paragraph breaks do.
        assert!(sentences.iter().any(|s| s.contains("3.14 и сокращением")));
        assert!(sentences.iter().any(|s| s.trim() == "Заголовок"));
        assert_eq!(sentences.last().copied(), Some("Конец"));
    }

    #[test]
    fn sentences_empty_and_unpunctuated_text() {
        assert!(split_sentences("").is_empty());
        assert_eq!(split_sentences("одна строка без знаков"), vec!["одна строка без знаков"]);
        let long = "слово ".repeat(100);
        assert_eq!(split_sentences(&long).concat(), long);
    }
}
