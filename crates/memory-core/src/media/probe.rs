//! ffprobe-backed media metadata.
//!
//! The external tool is optional: when it is missing the API returns `None`
//! and the atom keeps only what the archive and the tags know. Probing is
//! read-only, so it can never damage the original.

use crate::store::{Result, StoreError};
use std::path::Path;

/// One stream as ffprobe reports it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StreamInfo {
    /// `audio`, `video`, `subtitle`, ...
    pub kind: String,
    pub codec: String,
    pub duration_ms: Option<i64>,
}

/// What the container says about the file.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MediaInfo {
    pub format: Option<String>,
    pub duration_ms: Option<i64>,
    pub streams: Vec<StreamInfo>,
}

impl MediaInfo {
    /// Streams of one kind, e.g. all audio tracks.
    pub fn streams_of<'a>(
        &'a self,
        kind: &'a str,
    ) -> impl Iterator<Item = &'a StreamInfo> + 'a {
        self.streams.iter().filter(move |s| s.kind == kind)
    }
}

/// Probe a file with ffprobe. `Ok(None)` means ffprobe is not installed -
/// callers keep the file archived without derived metadata.
pub fn probe(path: &Path) -> Result<Option<MediaInfo>> {
    let output = match std::process::Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
    {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if !output.status.success() {
        return Err(StoreError::Invalid(format!(
            "ffprobe {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Ok(Some(parse_probe_json(&text)?))
}

/// Parse ffprobe JSON into the typed shape. Pure, so it is testable without
/// the tool.
fn parse_probe_json(text: &str) -> Result<MediaInfo> {
    let value: serde_json::Value = serde_json::from_str(text)?;
    let ms = |v: &serde_json::Value| {
        v.as_str()
            .and_then(|d| d.parse::<f64>().ok())
            .map(|seconds| (seconds * 1000.0) as i64)
    };
    let streams = value["streams"]
        .as_array()
        .map(|list| {
            list.iter()
                .map(|s| StreamInfo {
                    kind: s["codec_type"].as_str().unwrap_or("unknown").to_string(),
                    codec: s["codec_name"].as_str().unwrap_or("unknown").to_string(),
                    duration_ms: ms(&s["duration"]),
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(MediaInfo {
        format: value["format"]["format_name"].as_str().map(str::to_string),
        duration_ms: ms(&value["format"]["duration"]),
        streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_json_parses_format_and_streams() {
        let info = parse_probe_json(
            r#"{"format":{"format_name":"wav","duration":"1.500000"},
                "streams":[{"codec_type":"audio","codec_name":"pcm_s16le","duration":"1.500000"},
                           {"codec_type":"video","codec_name":"mjpeg"}]}"#,
        )
        .unwrap();
        assert_eq!(info.format.as_deref(), Some("wav"));
        assert_eq!(info.duration_ms, Some(1500));
        assert_eq!(info.streams.len(), 2);
        assert_eq!(info.streams_of("audio").count(), 1);
        assert_eq!(info.streams[0].codec, "pcm_s16le");
        assert_eq!(info.streams[1].duration_ms, None);
        assert_eq!(parse_probe_json("{}").unwrap(), MediaInfo::default());
    }

    #[test]
    fn probe_reads_a_real_wav_or_reports_ffprobe_missing() {
        // Contract: no ffprobe = None; ffprobe = real metadata.
        let dir = std::env::temp_dir().join(format!("astra-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("tone.wav");
        std::fs::write(&wav, tiny_wav()).unwrap();
        match probe(&wav).unwrap() {
            Some(info) => {
                assert_eq!(info.format.as_deref(), Some("wav"));
                assert!(info.duration_ms.unwrap_or(0) > 0);
                assert_eq!(info.streams_of("audio").count(), 1);
            }
            None => {
                // ffprobe is optional by contract: the caller keeps the file.
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 0.1 s of silence: 44-byte header + 1600 zero bytes at 8 kHz mono.
    fn tiny_wav() -> Vec<u8> {
        let data = vec![0u8; 1600];
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&8000u32.to_le_bytes());
        out.extend_from_slice(&16000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }
}
