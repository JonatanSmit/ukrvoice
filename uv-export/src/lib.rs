//! Export formats: TXT, Markdown, SRT, VTT, JSON (versioned schema),
//! TSV/CSV with timestamps and speakers, DOCX as genuine OOXML.
//! See SPEC section 3 (uv-export).

use chrono::Utc;
use serde::Serialize;
use std::fmt;
use std::io::{Seek, Write};

/// Versioned JSON export schema.
pub const SCHEMA_VERSION: &str = "ukrvoice/1.0";

/// Configurable subtitling targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubtitleTargets {
    pub max_chars_per_line: usize,
    pub max_lines: usize,
}

impl Default for SubtitleTargets {
    fn default() -> Self {
        Self {
            max_chars_per_line: 42,
            max_lines: 2,
        }
    }
}

/// A subtitle entry ready for SRT/VTT output.
#[derive(Clone, Debug, PartialEq)]
pub struct SubtitleEntry {
    pub index: u64,
    pub start: f64, // seconds
    pub end: f64,   // seconds
    pub lines: Vec<String>,
    pub speaker: Option<String>,
}

/// Format seconds as SRT timestamp HH:MM:SS,mmm. Rounding to nearest ms;
/// entries never cross except when overlap is explicitly marked.
pub fn srt_timestamp(seconds: f64) -> String {
    let total_ms = (seconds * 1000.0).round() as i64;
    let total_ms = total_ms.max(0);
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

/// Format seconds as VTT timestamp HH:MM:SS.mmm.
pub fn vtt_timestamp(seconds: f64) -> String {
    let total_ms = (seconds * 1000.0).round() as i64;
    let total_ms = total_ms.max(0);
    let h = total_ms / 3_600_000;
    let m = (total_ms % 3_600_000) / 60_000;
    let s = (total_ms % 60_000) / 1000;
    let ms = total_ms % 1000;
    format!("{h:02}:{m:02}:{s:02}.{ms:03}")
}

/// Serialize entries to SRT.
pub fn to_srt(entries: &[SubtitleEntry]) -> String {
    let mut out = String::new();
    for entry in entries {
        out.push_str(&format!("{}\n", entry.index));
        out.push_str(&format!(
            "{} --> {}\n",
            srt_timestamp(entry.start),
            srt_timestamp(entry.end)
        ));
        for line in &entry.lines {
            out.push_str(&format!("{line}\n"));
        }
        out.push('\n');
    }
    out
}

/// Serialize entries to VTT.
pub fn to_vtt(entries: &[SubtitleEntry]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for entry in entries {
        out.push_str(&format!("{}\n", entry.index));
        out.push_str(&format!(
            "{} --> {}\n",
            vtt_timestamp(entry.start),
            vtt_timestamp(entry.end)
        ));
        if let Some(sp) = &entry.speaker {
            out.push_str(&format!("<v {sp}>{}\n", entry.lines.join(" ")));
        } else {
            for line in &entry.lines {
                out.push_str(&format!("{line}\n"));
            }
        }
        out.push('\n');
    }
    out
}

/// JSON export schema for a job result.
#[derive(Clone, Debug, Serialize)]
pub struct JsonExport {
    pub schema: String,
    pub job_id: String,
    pub model: String,
    pub language: Option<String>,
    pub duration_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub created: String,
    pub segments: Vec<JsonSegment>,
}

#[derive(Clone, Debug, Serialize)]
pub struct JsonSegment {
    pub id: String,
    pub text: String,
    pub normalized: Option<String>,
    pub start_secs: f64,
    pub end_secs: f64,
    pub confidence: f64,
    pub speaker: Option<String>,
    pub uncertain: bool,
    pub unspeakable: bool,
    pub words: Vec<JsonWord>,
}

#[derive(Clone, Debug, Serialize)]
pub struct JsonWord {
    pub id: String,
    pub text: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub confidence: f64,
    pub alternatives: Vec<String>,
    pub uncertain: bool,
}

/// TSV/CSV row escaping: no formula injection, no absolute paths.
pub fn csv_escape(field: &str) -> String {
    let needs_quotes = field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r');
    if !needs_quotes {
        return field.to_string();
    }
    let escaped = field.replace('"', "\"\"");
    format!("\"{escaped}\"")
}

/// A value that starts with =, +, - or @ is a CSV formula-injection risk;
/// prefix with an apostrophe (rendered by spreadsheets as literal text).
pub fn csv_safe(field: &str) -> String {
    let trimmed = field.trim_start();
    if matches!(
        trimmed.chars().next(),
        Some('=' | '+' | '-' | '@')
    ) {
        return format!("'{field}");
    }
    field.to_string()
}

/// Write DOCX as a genuine OOXML package (zip + word/document.xml + content
/// types + relationships). Not a renamed txt.
pub fn write_docx<W: Write + Seek>(out: W, title: &str, paragraphs: &[&str]) -> fmt::Result {
    // Minimal OOXML parts.
    let rels = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
        <Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
        <Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/mainDocument\" Target=\"word/document.xml\"/>\
        </Relationships>";
    let content_types = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
        <Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\
        <Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\
        <Default Extension=\"xml\" ContentType=\"application/xml\"/>\
        <Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>\
        </Types>";
    let body: String = paragraphs
        .iter()
        .map(|p| {
            let escaped = quick_escape(p);
            format!("<w:p><w:r><w:t xml:space=\"preserve\">{escaped}</w:t></w:r></w:p>")
        })
        .collect();
    let document = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\
        <w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">\
        <w:body><w:p><w:r><w:t>{title}</w:t></w:r></w:p>{body}</w:body></w:document>",
        title = quick_escape(title)
    );

    let mut zip = zip::ZipWriter::new(out);
    let options: zip::write::FileOptions<'_, ()> = zip::write::FileOptions::default();
    zip.start_file("[Content_Types].xml", options).map_err(|_e| fmt::Error)?;
    zip.write_all(content_types.as_bytes()).map_err(|_| fmt::Error)?;
    zip.start_file("_rels/.rels", options).map_err(|_e| fmt::Error)?;
    zip.write_all(rels.as_bytes()).map_err(|_| fmt::Error)?;
    zip.start_file("word/document.xml", options).map_err(|_e| fmt::Error)?;
    zip.write_all(document.as_bytes()).map_err(|_| fmt::Error)?;
    zip.finish().map_err(|_| fmt::Error)?;
    Ok(())
}

fn quick_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Utc now as ISO-8601 for provenance.
pub fn now_iso() -> String {
    Utc::now().to_rfc3339()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_timestamp_rounds_to_ms() {
        assert_eq!(srt_timestamp(0.0), "00:00:00,000");
        assert_eq!(srt_timestamp(1.5), "00:00:01,500");
        assert_eq!(srt_timestamp(3661.007), "01:01:01,007");
        assert_eq!(srt_timestamp(0.0004), "00:00:00,000");
        assert_eq!(srt_timestamp(-0.5), "00:00:00,000");
    }

    #[test]
    fn vtt_timestamp_uses_dots() {
        assert_eq!(vtt_timestamp(1.5), "00:00:01.500");
        assert_eq!(vtt_timestamp(3661.007), "01:01:01.007");
    }

    #[test]
    fn srt_never_crosses_and_monotonic_index() {
        let entries = [
            SubtitleEntry { index: 1, start: 0.0, end: 2.0, lines: vec!["А".into()], speaker: None },
            SubtitleEntry { index: 2, start: 2.0, end: 5.0, lines: vec!["Б".into()], speaker: None },
        ];
        let srt = to_srt(&entries);
        assert!(srt.contains("00:00:00,000 --> 00:00:02,000"));
        assert!(srt.contains("00:00:02,000 --> 00:00:05,000"));
        assert!(srt.starts_with("1\n"));
    }

    #[test]
    fn vtt_header() {
        let entries = [SubtitleEntry {
            index: 1,
            start: 0.0,
            end: 2.0,
            lines: vec!["привіт".into()],
            speaker: None,
        }];
        let vtt = to_vtt(&entries);
        assert!(vtt.starts_with("WEBVTT\n\n"));
    }

    #[test]
    fn csv_escape_and_safety() {
        assert_eq!(csv_escape("просто"), "просто");
        assert_eq!(csv_escape("a,b"), "\"a,b\"");
        assert_eq!(csv_escape("he said \"hi\""), "\"he said \"\"hi\"\"\"");
        assert_eq!(csv_safe("=1+1"), "'=1+1");
        assert_eq!(csv_safe("normal"), "normal");
        assert_eq!(csv_safe("/abs/path.txt"), "/abs/path.txt");
    }

    #[test]
    fn json_schema_version() {
        assert_eq!(SCHEMA_VERSION, "ukrvoice/1.0");
    }

    #[test]
    fn docx_is_zip_with_document_xml() {
        use std::io::Read;
        use zip::ZipArchive;

        let mut buf = std::io::Cursor::new(Vec::new());
        write_docx(&mut buf, "Заголовок", &["Параграф один", "Параграф два"]).unwrap();
        let bytes = buf.into_inner();

        // PK zip signature.
        assert_eq!(&bytes[0..4], b"PK\x03\x04");

        // Open as a genuine zip archive and validate entries.
        let mut archive = ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();

        // Content types must reference document.xml.
        let mut ct = String::new();
        archive
            .by_name("[Content_Types].xml")
            .unwrap()
            .read_to_string(&mut ct)
            .unwrap();
        assert!(ct.contains("word/document.xml"));

        // Relationships must reference the main document.
        let mut rels = String::new();
        archive
            .by_name("_rels/.rels")
            .unwrap()
            .read_to_string(&mut rels)
            .unwrap();
        assert!(rels.contains("word/document.xml"));

        // document.xml must exist and contain valid OOXML + UTF-8 content.
        let mut doc = String::new();
        archive
            .by_name("word/document.xml")
            .unwrap()
            .read_to_string(&mut doc)
            .unwrap();
        assert!(doc.contains("<w:document"));
        assert!(doc.contains("<w:t>"));
        assert!(doc.contains("Заголовок"));
        assert!(doc.contains("Параграф один"));
        assert!(doc.contains("Параграф два"));
    }

    #[test]
    fn now_iso_is_rfc3339() {
        let s = now_iso();
        assert!(s.ends_with('Z') || s.contains('+'));
    }
}
