/// Fast, provider-free token estimate.
///
/// The goal is not to be exact, but to be consistently conservative enough for
/// budgeting: Latin words average ~4 chars per token, Cyrillic and CJK are
/// denser per character, punctuation counts as its own token.
pub fn estimate_tokens(text: &str) -> usize {
    let mut ascii_word_chars = 0usize;
    let mut wide_chars = 0usize;
    let mut punctuation = 0usize;

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '\'' || ch == '-' || ch == '_' {
            ascii_word_chars += 1;
        } else if ch.is_whitespace() {
            continue;
        } else if ch.is_ascii_punctuation() {
            punctuation += 1;
            ascii_word_chars += 1;
        } else {
            // Cyrillic, CJK, emoji: roughly one token per 1-2 chars.
            wide_chars += 1;
        }
    }

    let from_ascii = ascii_word_chars.div_ceil(4);
    let from_wide = wide_chars.div_ceil(2);
    (from_ascii + from_wide + punctuation / 2).max(1)
}

/// Longest prefix of `text` that fits into `max_tokens` (by estimate).
pub fn truncate_to_tokens(text: &str, max_tokens: usize) -> String {
    if estimate_tokens(text) <= max_tokens {
        return text.to_string();
    }
    let mut best = String::new();
    for (idx, _) in text.char_indices() {
        let prefix = &text[..idx];
        if estimate_tokens(prefix) > max_tokens {
            break;
        }
        best = prefix.to_string();
    }
    best.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latin_text() {
        let n = estimate_tokens("the quick brown fox jumps over the lazy dog");
        assert!((5..=15).contains(&n), "got {n}");
    }

    #[test]
    fn cyrillic_text() {
        let n = estimate_tokens("привет, как дела? меня зовут Саша");
        assert!(n > 0);
    }

    #[test]
    fn empty_is_minimum_one() {
        assert_eq!(estimate_tokens(""), 1);
    }
}
