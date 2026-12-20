//! Music tags: what the file says about itself.
//!
//! Dependency-free readers for the common tag containers. Anything
//! unreadable yields `None`, never garbage: a caption is either real text
//! from the file or absent.

/// Music tags worth remembering when nothing else describes the file.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MusicTags {
    pub title: Option<String>,
    pub artist: Option<String>,
    pub album: Option<String>,
}

impl MusicTags {
    fn is_empty(&self) -> bool {
        self.title.is_none() && self.artist.is_none() && self.album.is_none()
    }

    /// One human line, e.g. `Artist - Title (Album)`.
    pub fn caption(&self) -> Option<String> {
        let mut line = String::new();
        if let Some(artist) = &self.artist {
            line.push_str(artist);
        }
        if let Some(title) = &self.title {
            if !line.is_empty() {
                line.push_str(" - ");
            }
            line.push_str(title);
        }
        if let Some(album) = &self.album {
            if line.is_empty() {
                line.push_str(album);
            } else {
                line.push_str(&format!(" ({album})"));
            }
        }
        (!line.is_empty()).then_some(line)
    }
}

/// Tags of an audio file, if it carries any. Reads ID3v2 (2.3/2.4) and
/// falls back to ID3v1; a file without tags yields `None`.
pub fn music_tags(bytes: &[u8]) -> Option<MusicTags> {
    let mut tags = id3v2(bytes).unwrap_or_default();
    if let Some(v1) = id3v1(bytes) {
        tags.title = tags.title.or(v1.title);
        tags.artist = tags.artist.or(v1.artist);
        tags.album = tags.album.or(v1.album);
    }
    (!tags.is_empty()).then_some(tags)
}

fn id3v2(bytes: &[u8]) -> Option<MusicTags> {
    if !bytes.starts_with(b"ID3") || bytes.len() < 10 {
        return None;
    }
    let major = bytes[3];
    // Unsync/extended-header variants are skipped rather than misread.
    if bytes[5] != 0 || !(major == 3 || major == 4) {
        return None;
    }
    let size = syncsafe(&bytes[6..10]);
    let mut body = &bytes[10..(10 + size).min(bytes.len())];
    let mut tags = MusicTags::default();
    while body.len() >= 10 {
        let id = &body[..4];
        if !id.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()) {
            break;
        }
        let frame_size = match major {
            4 => syncsafe(&body[4..8]),
            _ => u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize,
        };
        if frame_size == 0 || body.len() < 10 + frame_size {
            break;
        }
        let data = &body[10..10 + frame_size];
        match id {
            b"TIT2" => tags.title = text_frame(data),
            b"TPE1" => tags.artist = text_frame(data),
            b"TALB" => tags.album = text_frame(data),
            _ => {}
        }
        body = &body[10 + frame_size..];
    }
    Some(tags)
}

fn id3v1(bytes: &[u8]) -> Option<MusicTags> {
    let tag = bytes.get(bytes.len().checked_sub(128)?..)?;
    if !tag.starts_with(b"TAG") {
        return None;
    }
    let field = |range: std::ops::Range<usize>| {
        let text = String::from_utf8_lossy(&tag[range])
            .trim_matches('\0')
            .trim()
            .to_string();
        (!text.is_empty()).then_some(text)
    };
    Some(MusicTags {
        title: field(3..33),
        artist: field(33..63),
        album: field(63..93),
    })
}

/// Decode one ID3v2 text frame (encoding byte + text).
fn text_frame(data: &[u8]) -> Option<String> {
    let (encoding, text) = data.split_first()?;
    let decoded = match encoding {
        0 => text.iter().map(|b| *b as char).collect::<String>(),
        1 => {
            let (little, body) = if text.starts_with(&[0xFF, 0xFE]) {
                (true, &text[2..])
            } else if text.starts_with(&[0xFE, 0xFF]) {
                (false, &text[2..])
            } else {
                (false, text)
            };
            decode_utf16(body, little)
        }
        2 => decode_utf16(text, false),
        3 => String::from_utf8_lossy(text).into_owned(),
        _ => return None,
    };
    let trimmed = decoded.trim_matches('\0').trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn decode_utf16(bytes: &[u8], little: bool) -> String {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| {
            if little {
                u16::from_le_bytes([c[0], c[1]])
            } else {
                u16::from_be_bytes([c[0], c[1]])
            }
        })
        .collect();
    String::from_utf16_lossy(&units)
}

/// ID3 sizes are 28-bit values stored 7 bits per byte.
fn syncsafe(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .fold(0, |acc, b| (acc << 7) | (*b as usize & 0x7F))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn music_tags_read_id3v2_and_fall_back_to_v1() {
        fn sync(n: usize) -> [u8; 4] {
            [
                ((n >> 21) & 0x7F) as u8,
                ((n >> 14) & 0x7F) as u8,
                ((n >> 7) & 0x7F) as u8,
                (n & 0x7F) as u8,
            ]
        }
        fn frame(id: &[u8; 4], data: &[u8]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(id);
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(&[0, 0]);
            out.extend_from_slice(data);
            out
        }

        let mut body = Vec::new();
        body.extend(frame(b"TIT2", &[&[3u8][..], "Песня".as_bytes()].concat()));
        body.extend(frame(b"TPE1", &[&[0u8][..], b"Artist"].concat()));

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"ID3\x03\x00\x00");
        bytes.extend_from_slice(&sync(body.len()));
        bytes.extend_from_slice(&body);
        // ID3v1 only adds the album: v2 fields win, v1 fills the gap.
        let mut v1 = [0u8; 128];
        v1[..3].copy_from_slice(b"TAG");
        v1[63..68].copy_from_slice(b"Album");
        bytes.extend_from_slice(&v1);

        let tags = music_tags(&bytes).unwrap();
        assert_eq!(tags.title.as_deref(), Some("Песня"));
        assert_eq!(tags.artist.as_deref(), Some("Artist"));
        assert_eq!(tags.album.as_deref(), Some("Album"));
        assert_eq!(tags.caption().as_deref(), Some("Artist - Песня (Album)"));

        assert_eq!(music_tags(b"no tags at all"), None);
        assert_eq!(music_tags(&[]), None);
    }
}
