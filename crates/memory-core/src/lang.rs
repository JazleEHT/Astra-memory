//! Cheap script-based language detection.
//!
//! This is a heuristic, not a classifier: it reads the writing system and a
//! few distinctive marks (kana, hangul) and returns a short language tag.
//! It exists so every atom carries a `lang` and queries can prefer the same
//! language; a real multilingual model can refine it later. Content is never
//! rewritten - `lang` is metadata.

/// Short language tag: `ru`, `en`, `zh`, `ja`, `ko`, `ar`, `he`, `und`.
pub fn detect(text: &str) -> &'static str {
    let mut cyrillic = 0usize;
    let mut latin = 0usize;
    let mut han = 0usize;
    let mut kana = 0usize;
    let mut hangul = 0usize;
    let mut arabic = 0usize;
    let mut hebrew = 0usize;

    for ch in text.chars() {
        match ch as u32 {
            0x0400..=0x04FF => cyrillic += 1,
            0x0041..=0x005A | 0x0061..=0x007A | 0x00C0..=0x024F => latin += 1,
            0x4E00..=0x9FFF => han += 1,
            0x3040..=0x30FF => kana += 1,
            0xAC00..=0xD7AF => hangul += 1,
            0x0600..=0x06FF => arabic += 1,
            0x0590..=0x05FF => hebrew += 1,
            _ => {}
        }
    }

    // Strict `>` keeps the first maximum: on a tie the earlier script wins
    // (Cyrillic over Latin), which is deterministic and documented.
    let mut best = (0usize, "und");
    for (count, tag) in [
        (kana, "ja"),
        (hangul, "ko"),
        (han, "zh"),
        (arabic, "ar"),
        (hebrew, "he"),
        (cyrillic, "ru"),
        (latin, "en"),
    ] {
        if count > best.0 {
            best = (count, tag);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_scripts() {
        assert_eq!(detect("Привет, как дела?"), "ru");
        assert_eq!(detect("Hello, how are you?"), "en");
        assert_eq!(detect("こんにちは世界"), "ja");
        assert_eq!(detect("你好世界"), "zh");
        assert_eq!(detect("안녕하세요"), "ko");
        assert_eq!(detect("مرحبا بالعالم"), "ar");
        assert_eq!(detect("שלום עולם"), "he");
        assert_eq!(detect("1234 !? ..."), "und");
    }

    #[test]
    fn mixed_text_picks_the_dominant_script() {
        assert_eq!(detect("Paris — это Париж, столица Франции"), "ru");
        assert_eq!(detect("Париж (Paris)"), "ru");
    }
}
