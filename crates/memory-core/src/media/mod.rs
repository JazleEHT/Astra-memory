//! Media: the archive of original bytes plus per-type readers.
//!
//! Original bytes (images, audio, video) live outside the memory DB as
//! `<root>/<sha[0..2]>/<sha256>.<ext>`: the same file is stored once, and the
//! atom carries only a pointer. Losing the archive loses no memory text -
//! transcripts, captions and descriptions are separate atoms.
//!
//! Everything here is split by concern so a type can be dropped without
//! touching the others: [`music`] reads tags, [`probe`] asks ffprobe for
//! container metadata. The core only depends on this module.

pub mod music;
pub mod probe;

pub use music::{music_tags, MusicTags};

use crate::store::Result;
use std::path::{Path, PathBuf};

/// One stored media file: content identity plus where it lives.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MediaFile {
    pub sha256: String,
    pub mime: String,
    pub bytes: u64,
    pub path: PathBuf,
}

/// Content-addressed store for original media bytes.
pub struct MediaArchive {
    root: PathBuf,
}

impl MediaArchive {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Store `bytes` and return their content address. Idempotent: the same
    /// bytes are written once. Atomic: a temp file is renamed into place, so
    /// a crash never leaves a half file under the final name.
    pub fn put(&self, bytes: &[u8], mime: &str) -> Result<MediaFile> {
        let sha256 = sha256_hex(bytes);
        let dir = self.root.join(&sha256[..2]);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("{sha256}.{}", extension_for(mime)));
        if !path.exists() {
            let tmp = dir.join(format!(".{sha256}.tmp"));
            std::fs::write(&tmp, bytes)?;
            std::fs::rename(&tmp, &path)?;
        }
        Ok(MediaFile {
            sha256,
            mime: mime.to_string(),
            bytes: bytes.len() as u64,
            path,
        })
    }
}

/// Hex sha256 of the bytes: the content identity.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// File extension for a mime type; `bin` when unknown.
fn extension_for(mime: &str) -> &'static str {
    match mime {
        "image/jpeg" => "jpg",
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "image/svg+xml" => "svg",
        "audio/mpeg" => "mp3",
        "audio/ogg" => "ogg",
        "audio/wav" => "wav",
        "audio/mp4" => "m4a",
        "audio/flac" => "flac",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        "video/x-msvideo" => "avi",
        _ => "bin",
    }
}

/// Mime type for a media file extension; `None` for text-like or unknown
/// formats, which go through the document pipeline instead.
pub fn media_mime(extension: &str) -> Option<&'static str> {
    match extension.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => Some("image/jpeg"),
        "png" => Some("image/png"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        "svg" => Some("image/svg+xml"),
        "mp3" => Some("audio/mpeg"),
        "ogg" | "opus" => Some("audio/ogg"),
        "wav" => Some("audio/wav"),
        "m4a" => Some("audio/mp4"),
        "flac" => Some("audio/flac"),
        "mp4" | "m4v" | "mov" => Some("video/mp4"),
        "webm" | "mkv" => Some("video/webm"),
        "avi" => Some("video/x-msvideo"),
        _ => None,
    }
}

/// Mime type from magic bytes: recognises a media file even when its
/// extension lies or is missing. `None` for anything unknown (text included),
/// which then keeps the document path.
pub fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"ID3") {
        return Some("audio/mpeg");
    }
    if bytes.starts_with(b"OggS") {
        return Some("audio/ogg");
    }
    if bytes.starts_with(b"fLaC") {
        return Some("audio/flac");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" {
        return match &bytes[8..12] {
            b"WAVE" => Some("audio/wav"),
            b"WEBP" => Some("image/webp"),
            b"AVI " => Some("video/x-msvideo"),
            _ => None,
        };
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Some(if &bytes[8..11] == b"M4A" {
            "audio/mp4"
        } else {
            "video/mp4"
        });
    }
    if bytes.starts_with(b"\x1aE\xdf\xa3") {
        return Some("video/webm");
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF8") {
        return Some("image/gif");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_bytes_are_stored_once_and_paths_are_content_addressed() {
        let dir = std::env::temp_dir().join(format!("astra-media-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let archive = MediaArchive::new(&dir);
        let first = archive.put(b"image-bytes", "image/png").unwrap();
        let second = archive.put(b"image-bytes", "image/png").unwrap();
        assert_eq!(first, second, "same content, same address");
        assert!(first.path.exists());
        assert_eq!(
            first.path.file_name().unwrap().to_str().unwrap(),
            format!("{}.png", first.sha256)
        );
        assert_eq!(first.path.parent().unwrap(), dir.join(&first.sha256[..2]));
        assert_eq!(first.bytes, 11);

        // Different bytes never share a file.
        let other = archive.put(b"other", "image/png").unwrap();
        assert_ne!(other.sha256, first.sha256);
        assert!(other.path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sniff_recognises_containers_by_magic_not_extension() {
        assert_eq!(sniff_mime(b"ID3\x03\x00\x00rest"), Some("audio/mpeg"));
        assert_eq!(sniff_mime(b"OggS....rest"), Some("audio/ogg"));
        assert_eq!(sniff_mime(b"fLaC....rest"), Some("audio/flac"));
        assert_eq!(sniff_mime(b"RIFF\x00\x00\x00\x00WAVEfmt "), Some("audio/wav"));
        assert_eq!(sniff_mime(b"RIFF\x00\x00\x00\x00WEBPVP8 "), Some("image/webp"));
        assert_eq!(sniff_mime(b"\x00\x00\x00\x20ftypM4A \x00\x00"), Some("audio/mp4"));
        assert_eq!(sniff_mime(b"\x00\x00\x00\x20ftypisom\x00\x00"), Some("video/mp4"));
        assert_eq!(sniff_mime(b"\x1aE\xdf\xa3rest"), Some("video/webm"));
        assert_eq!(sniff_mime(&[0x89, b'P', b'N', b'G', 0x0d]), Some("image/png"));
        assert_eq!(sniff_mime(&[0xFF, 0xD8, 0xFF, 0xE0]), Some("image/jpeg"));
        assert_eq!(sniff_mime(b"GIF89a"), Some("image/gif"));
        assert_eq!(sniff_mime("обычный текст".as_bytes()), None);
        assert_eq!(sniff_mime(&[]), None);
    }
}
