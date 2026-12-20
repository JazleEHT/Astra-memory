//! EPUB reader: spine-ordered chapters as plain text.
//!
//! Only text is extracted: the EPUB stays the source of truth on disk, and
//! every chapter is returned in reading order so chunking can be lossless.

use crate::store::{Result, StoreError};
use quick_xml::events::Event;
use quick_xml::{Reader, XmlVersion};
use std::io::{Cursor, Read};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EpubChapter {
    /// Original manifest href (relative to the OPF).
    pub href: String,
    pub text: String,
    /// Images the chapter references, already read from the archive.
    #[serde(default)]
    pub images: Vec<EpubImage>,
}

/// One image referenced by a chapter, resolved and read.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EpubImage {
    /// Path inside the archive, resolved relative to the chapter.
    pub href: String,
    pub mime: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct EpubBook {
    pub title: Option<String>,
    pub author: Option<String>,
    pub chapters: Vec<EpubChapter>,
    /// Spine items that were listed but missing or unreadable in the archive.
    /// Never silently dropped: a gap in a book must be visible to the caller.
    pub missing: Vec<String>,
}

/// Parse an EPUB from raw bytes. Malformed XHTML never aborts a book: it
/// falls back to a tolerant tag stripper so no text is lost.
pub fn read_epub(bytes: &[u8]) -> Result<EpubBook> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))
        .map_err(|e| StoreError::Invalid(format!("epub zip: {e}")))?;
    let container = read_entry(&mut archive, "META-INF/container.xml")?;
    let opf_path = parse_container(&container)
        .ok_or_else(|| StoreError::Invalid("epub: no rootfile in container".into()))?;
    let opf = read_entry(&mut archive, &opf_path)?;
    let parsed = parse_opf(&opf);
    let base = opf_path
        .rsplit_once('/')
        .map(|(dir, _)| dir.to_string())
        .unwrap_or_default();

    let mut book = EpubBook {
        title: parsed.title,
        author: parsed.author,
        chapters: Vec::new(),
        missing: Vec::new(),
    };
    for href in parsed.spine {
        let mut path = if base.is_empty() {
            href.clone()
        } else {
            format!("{base}/{href}")
        };
        path = path.split('#').next().unwrap_or(&path).replace("%20", " ");
        let data = match read_entry_bytes(&mut archive, &path) {
            Ok(data) => data,
            Err(_) => {
                book.missing.push(href);
                continue;
            }
        };
        let text = html_to_text(&data);
        let chapter_dir = path
            .rsplit_once('/')
            .map(|(dir, _)| dir.to_string())
            .unwrap_or_default();
        let mut images = Vec::new();
        for src in html_images(&data) {
            let resolved = resolve_path(&chapter_dir, &src);
            if let Ok(bytes) = read_entry_bytes(&mut archive, &resolved) {
                images.push(EpubImage {
                    mime: mime_for(&resolved).to_string(),
                    href: resolved,
                    bytes,
                });
            }
        }
        if !text.trim().is_empty() || !images.is_empty() {
            book.chapters.push(EpubChapter { href, text, images });
        }
    }
    Ok(book)
}

fn read_entry_bytes<R: Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    name: &str,
) -> Result<Vec<u8>> {
    let mut f = archive
        .by_name(name)
        .map_err(|e| StoreError::Invalid(format!("epub entry {name}: {e}")))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .map_err(|e| StoreError::Invalid(format!("epub read {name}: {e}")))?;
    Ok(buf)
}

fn read_entry<R: Read + std::io::Seek>(archive: &mut zip::ZipArchive<R>, name: &str) -> Result<String> {
    let bytes = read_entry_bytes(archive, name)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_container(xml: &str) -> Option<String> {
    let mut reader = Reader::from_str(xml);
    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) | Ok(Event::Empty(e))
                if e.local_name().as_ref() == "rootfile" =>
            {
                for attr in e.attributes().flatten() {
                    if attr.key.local_name().as_ref() == "full-path" {
                        return attr
                            .normalized_value(XmlVersion::default())
                            .ok()
                            .map(|v| v.into_owned());
                    }
                }
            }
            Ok(Event::Eof) | Err(_) => return None,
            _ => {}
        }
    }
}

#[derive(Default)]
struct Opf {
    title: Option<String>,
    author: Option<String>,
    spine: Vec<String>,
}

fn parse_opf(xml: &str) -> Opf {
    use std::collections::HashMap;

    let mut manifest: HashMap<String, String> = HashMap::new();
    let mut spine_ids: Vec<String> = Vec::new();
    let mut opf = Opf::default();
    let mut capture: Option<bool> = None; // Some(true) title, Some(false) creator
    let mut capture_text = String::new();
    let mut reader = Reader::from_str(xml);

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "title" => {
                    capture = Some(true);
                    capture_text.clear();
                }
                "creator" => {
                    capture = Some(false);
                    capture_text.clear();
                }
                "item" => opf_item(&e, &mut manifest),
                "itemref" => opf_itemref(&e, &mut spine_ids),
                _ => {}
            },
            Ok(Event::Empty(e)) => match e.local_name().as_ref() {
                "item" => opf_item(&e, &mut manifest),
                "itemref" => opf_itemref(&e, &mut spine_ids),
                _ => {}
            },
            Ok(Event::Text(t)) => {
                if capture.is_some() {
                    capture_text.push_str(&t.xml_content(XmlVersion::default()));
                }
            }
            Ok(Event::GeneralRef(r)) => {
                if capture.is_some() {
                    push_ref(&mut capture_text, &r);
                }
            }
            Ok(Event::End(e)) => {
                if matches!(e.local_name().as_ref(), "title" | "creator") {
                    let s = capture_text.trim();
                    if !s.is_empty() {
                        if capture == Some(true) {
                            opf.title.get_or_insert_with(|| s.to_string());
                        } else {
                            opf.author.get_or_insert_with(|| s.to_string());
                        }
                    }
                    capture = None;
                    capture_text.clear();
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    opf.spine = spine_ids
        .into_iter()
        .filter_map(|id| manifest.get(&id).cloned())
        .collect();
    opf
}

fn opf_item(e: &quick_xml::events::BytesStart, manifest: &mut std::collections::HashMap<String, String>) {
    let mut id = None;
    let mut href = None;
    let mut is_html = false;
    for attr in e.attributes().flatten() {
        match attr.key.local_name().as_ref() {
            "id" => id = attr.normalized_value(XmlVersion::default()).ok().map(|v| v.into_owned()),
            "href" => href = attr.normalized_value(XmlVersion::default()).ok().map(|v| v.into_owned()),
            "media-type" => {
                is_html = attr
                    .normalized_value(XmlVersion::default())
                    .map(|v| v.contains("html"))
                    .unwrap_or(false)
            }
            _ => {}
        }
    }
    if let (Some(id), Some(href)) = (id, href) {
        let looks_html = is_html
            || href.ends_with(".xhtml")
            || href.ends_with(".html")
            || href.ends_with(".htm");
        if looks_html {
            manifest.insert(id, href);
        }
    }
}

fn opf_itemref(e: &quick_xml::events::BytesStart, spine_ids: &mut Vec<String>) {
    for attr in e.attributes().flatten() {
        if attr.key.local_name().as_ref() == "idref" {
            if let Ok(v) = attr.normalized_value(XmlVersion::default()) {
                spine_ids.push(v.into_owned());
            }
        }
    }
}

/// Append one `&ref;` / `&#N;` event as text.
fn push_ref(out: &mut String, r: &quick_xml::events::BytesRef) {
    match r.resolve_char_ref() {
        Ok(Some(ch)) => out.push(ch),
        _ => match r.as_ref() {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            "nbsp" => out.push(' '),
            other => {
                out.push('&');
                out.push_str(other);
                out.push(';');
            }
        },
    }
}

/// Image references (`<img src>`) in document order.
fn html_images(bytes: &[u8]) -> Vec<String> {
    let mut reader = Reader::from_reader(bytes);
    let mut out: Vec<String> = Vec::new();
    loop {
        match reader.read_event() {
            Ok(Event::Start(e) | Event::Empty(e)) if e.local_name().as_ref() == "img" => {
                for attr in e.attributes().flatten() {
                    if attr.key.local_name().as_ref() == "src" {
                        if let Ok(value) = attr.normalized_value(XmlVersion::default()) {
                            out.push(value.into_owned());
                        }
                    }
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    out
}

/// Resolve `src` (a relative reference) against the directory of the file
/// that contains it. Handles `.`, `..`, `%20` and strips `#`/`?` suffixes.
fn resolve_path(base: &str, src: &str) -> String {
    let src = src.split(['#', '?']).next().unwrap_or(src);
    let cleaned = src.replace("%20", " ");
    let mut parts: Vec<&str> = if cleaned.starts_with('/') {
        Vec::new()
    } else {
        base.split('/').filter(|p| !p.is_empty()).collect()
    };
    for part in cleaned.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// Mime type from the file extension; octet-stream when unknown.
fn mime_for(path: &str) -> &'static str {
    match path
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "wav" => "audio/wav",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        _ => "application/octet-stream",
    }
}

fn html_to_text(bytes: &[u8]) -> String {    let mut reader = Reader::from_reader(bytes);
    let mut out = String::new();
    let mut skip = 0usize;
    let mut failed = false;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "script" | "style" | "head" => skip += 1,
                "p" | "div" | "br" | "li" | "tr" | "section" | "article" | "h1"
                | "h2" | "h3" | "h4" | "h5" | "h6" => out.push('\n'),
                _ => {}
            },
            Ok(Event::Empty(e)) => {
                if matches!(e.local_name().as_ref(), "br" | "p" | "div") {
                    out.push('\n');
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "script" | "style" | "head" => skip = skip.saturating_sub(1),
                "p" | "div" | "li" | "tr" | "section" | "article" | "h1" | "h2"
                | "h3" | "h4" | "h5" | "h6" => out.push('\n'),
                _ => {}
            },
            Ok(Event::Text(t)) => {
                if skip == 0 {
                    let raw = t.xml_content(XmlVersion::default());
                    if let Ok(s) = quick_xml::escape::unescape(&raw) {
                        out.push_str(&s);
                    }
                }
            }
            Ok(Event::GeneralRef(r)) => {
                if skip == 0 {
                    push_ref(&mut out, &r);
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => {
                failed = true;
                break;
            }
            _ => {}
        }
    }
    if failed {
        // Sloppy XHTML: keep every character outside tags.
        return normalize_ws(&strip_tags(bytes));
    }
    normalize_ws(&out)
}

fn strip_tags(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(bytes);
    let mut out = String::new();
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
}

fn normalize_ws(s: &str) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    let mut newlines = 0usize;
    for ch in s.chars() {
        if ch == '\n' {
            newlines += 1;
            pending_space = false;
            if newlines <= 2 {
                out.push('\n');
            }
        } else if ch.is_whitespace() {
            pending_space = true;
        } else {
            if pending_space && !out.ends_with([' ', '\n']) {
                out.push(' ');
            }
            pending_space = false;
            newlines = 0;
            out.push(ch);
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_finds_rootfile() {
        let xml = r#"<?xml version="1.0"?>
            <container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
              <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
            </container>"#;
        assert_eq!(parse_container(xml).as_deref(), Some("OEBPS/content.opf"));
    }

    #[test]
    fn opf_resolves_spine_order_and_metadata() {
        let xml = r#"<?xml version="1.0"?>
            <package xmlns="http://www.idpf.org/2007/opf" version="3.0">
              <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                <dc:title>Метро 2034</dc:title>
                <dc:creator>Дмитрий Глуховский</dc:creator>
              </metadata>
              <manifest>
                <item id="a" href="chap2.xhtml" media-type="application/xhtml+xml"/>
                <item id="" href="chap1.xhtml" media-type="application/xhtml+xml"/>
                <item id="img" href="cover.jpg" media-type="image/jpeg"/>
              </manifest>
              <spine>
                <itemref idref=""/>
                <itemref idref="a"/>
              </spine>
            </package>"#;
        let opf = parse_opf(xml);
        assert_eq!(opf.title.as_deref(), Some("Метро 2034"));
        assert_eq!(opf.author.as_deref(), Some("Дмитрий Глуховский"));
        assert_eq!(opf.spine, vec!["chap1.xhtml", "chap2.xhtml"]);
    }

    #[test]
    fn html_text_keeps_prose_and_drops_scripts() {
        let html = "<html><head><title>x</title><style>p{color:red}</style></head>\
                    <body><h1>Глава</h1><p>Привет &amp; мир</p>\
                    <p>второй абзац</p><script>bad()</script></body></html>";
        let text = html_to_text(html.as_bytes());
        assert!(text.contains("Глава"));
        assert!(text.contains("Привет & мир"));
        assert!(text.contains("второй абзац"));
        assert!(!text.contains("bad()"));
        assert!(!text.contains("color:red"));
    }

    /// The books in `docs/` are the real-world corpus: every EPUB there must
    /// yield chapters with substantial text.
    #[test]
    fn reads_the_repo_epub_corpus() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
        let mut books = 0;
        for entry in std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("epub corpus {}: {e}", dir.display()))
            .flatten()
        {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("epub") {
                continue;
            }
            let bytes = std::fs::read(&path).unwrap();
            let book = read_epub(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(!book.chapters.is_empty(), "{}: no chapters", path.display());
            let chars: usize = book.chapters.iter().map(|c| c.text.chars().count()).sum();
            assert!(chars > 1000, "{}: only {chars} chars", path.display());
            books += 1;
        }
        assert!(books > 0, "no .epub fixtures in {}", dir.display());
    }

    #[test]
    fn malformed_html_falls_back_without_losing_text() {
        let html = "<p>первый &nbsp; кусок <b>жирный</p><p>второй</p";
        let text = html_to_text(html.as_bytes());
        assert!(text.contains("первый"));
        assert!(text.contains("жирный"));
    }

    #[test]
    fn missing_spine_entries_are_reported_not_dropped() {
        use std::io::Write;
        let mut buffer = std::io::Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut buffer);
            let options = zip::write::SimpleFileOptions::default();
            zip.start_file("META-INF/container.xml", options).unwrap();
            zip.write_all(
                br#"<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"#,
            )
            .unwrap();
            zip.start_file("OEBPS/content.opf", options).unwrap();
            zip.write_all(
                br#"<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf">
  <manifest>
    <item id="a" href="real.xhtml" media-type="application/xhtml+xml"/>
    <item id="b" href="missing.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="a"/><itemref idref="b"/></spine>
</package>"#,
            )
            .unwrap();
            zip.start_file("OEBPS/real.xhtml", options).unwrap();
            zip.write_all(
                b"<html><body><p>real text</p><img src=\"img/pic.png\"/></body></html>",
            )
            .unwrap();
            zip.start_file("OEBPS/img/pic.png", options).unwrap();
            zip.write_all(b"png-bytes").unwrap();
            zip.finish().unwrap();
        }
        let book = read_epub(buffer.get_ref()).unwrap();
        assert_eq!(book.chapters.len(), 1);
        assert_eq!(book.chapters[0].text.trim(), "real text");
        assert_eq!(book.chapters[0].images.len(), 1);
        assert_eq!(book.chapters[0].images[0].href, "OEBPS/img/pic.png");
        assert_eq!(book.chapters[0].images[0].mime, "image/png");
        assert_eq!(book.chapters[0].images[0].bytes, b"png-bytes");
        assert_eq!(
            book.missing,
            vec!["missing.xhtml"],
            "a gap in the spine is reported, never silently dropped"
        );
    }

    #[test]
    fn relative_paths_resolve_inside_the_archive() {
        assert_eq!(resolve_path("OEBPS/text", "../Images/a.jpg"), "OEBPS/Images/a.jpg");
        assert_eq!(resolve_path("OEBPS", "./pic%20one.png"), "OEBPS/pic one.png");
        assert_eq!(resolve_path("OEBPS/text", "img/x.png#frag"), "OEBPS/text/img/x.png");
        assert_eq!(resolve_path("", "../up.png"), "up.png");
    }
}
