//! Core domain types for UkrVoice.
//!
//! Versioned IDs, Job, MediaInfo, AudioTime, Segment, Word, alternatives,
//! Confidence, SpeakerId, LanguageSpan, model provenance, typed Error.
//! Not tied to GPU, GUI, or the filesystem.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroU64;
use thiserror::Error;
use uuid::Uuid;

/// Versioned, domain-scoped identifier. The major version allows migrating
/// identifiers when the schema changes without colliding with older records.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VersionedId {
    pub major: u16,
    pub minor: u16,
    pub inner: Uuid,
}

impl VersionedId {
    pub fn new(major: u16, minor: u16) -> Self {
        Self {
            major,
            minor,
            inner: Uuid::new_v4(),
        }
    }

    pub fn from_uuid(major: u16, minor: u16, inner: Uuid) -> Self {
        Self { major, minor, inner }
    }
}

impl Default for VersionedId {
    fn default() -> Self {
        Self::new(1, 0)
    }
}

impl fmt::Display for VersionedId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "uv:{}.{}:{}", self.major, self.minor, self.inner)
    }
}

/// A job identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct JobId(pub VersionedId);

impl JobId {
    pub fn new() -> Self {
        Self(VersionedId::new(1, 0))
    }
}

impl Default for JobId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A model identifier with provenance (source, license, revision, sha256).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelId {
    pub name: String,
    pub version: String,
    pub source: String,
    pub license: String,
    pub revision: Option<String>,
    pub sha256: Option<String>,
    pub bytes: Option<u64>,
}

impl ModelId {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            source: String::new(),
            license: String::new(),
            revision: None,
            sha256: None,
            bytes: None,
        }
    }
}

/// Wall-clock time of an event, with provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EventTime {
    pub secs: u64,
    pub nanos: u32,
}

impl EventTime {
    pub fn from_seconds_f64(seconds: f64) -> Self {
        let secs = seconds.trunc() as u64;
        let nanos = ((seconds.fract()) * 1_000_000_000.0).round() as u32;
        Self { secs, nanos }
    }

    pub fn as_seconds_f64(self) -> f64 {
        self.secs as f64 + self.nanos as f64 / 1_000_000_000.0
    }
}

/// Audio time position in a concrete stream (sample rate aware).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AudioTime {
    pub sample: u64,
    pub sample_rate: u32,
}

impl AudioTime {
    pub fn new(sample: u64, sample_rate: u32) -> Self {
        Self { sample, sample_rate }
    }

    pub fn as_seconds_f64(self) -> f64 {
        self.sample as f64 / self.sample_rate as f64
    }

    pub fn to_event_time(self) -> EventTime {
        EventTime::from_seconds_f64(self.as_seconds_f64())
    }
}

/// Information about a media file (without decoding it).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: std::path::PathBuf,
    pub sha256: Option<String>,
    pub duration_secs: Option<f64>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub codec: Option<String>,
    pub container: Option<String>,
    pub bitrate: Option<u64>,
    pub size_bytes: Option<u64>,
    pub modified: Option<DateTime<Utc>>,
}

impl MediaInfo {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self {
            path: path.into(),
            sha256: None,
            duration_secs: None,
            sample_rate: None,
            channels: None,
            codec: None,
            container: None,
            bitrate: None,
            size_bytes: None,
            modified: None,
        }
    }
}

/// Confidence in [0.0, 1.0].
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Confidence(pub f64);

impl Confidence {
    pub fn new(value: f64) -> Result<Self, ConfidenceError> {
        if !(0.0..=1.0).contains(&value) || value.is_nan() {
            return Err(ConfidenceError(value));
        }
        Ok(Self(value))
    }

    pub fn value(self) -> f64 {
        self.0
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceError(pub f64);

impl fmt::Display for ConfidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "confidence out of range [0,1]: {}", self.0)
    }
}

impl std::error::Error for ConfidenceError {}

/// A single recognized word with alternatives and timing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub id: VersionedId,
    pub text: String,
    pub normalized: Option<String>,
    pub start: EventTime,
    pub end: EventTime,
    pub confidence: Confidence,
    pub alternatives: Vec<WordAlternative>,
    pub speaker: Option<SpeakerId>,
    pub language: Option<LanguageSpan>,
    pub uncertain: bool,
}

impl Word {
    pub fn new(
        text: impl Into<String>,
        start: EventTime,
        end: EventTime,
        confidence: Confidence,
    ) -> Self {
        Self {
            id: VersionedId::default(),
            text: text.into(),
            normalized: None,
            start,
            end,
            confidence,
            alternatives: Vec::new(),
            speaker: None,
            language: None,
            uncertain: false,
        }
    }
}

/// An alternative hypothesis for a word.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WordAlternative {
    pub text: String,
    pub confidence: Confidence,
}

/// A speaker label (opaque, never a guess at identity/gender/emotion).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpeakerId(pub NonZeroU64);

impl SpeakerId {
    pub const UNSPECIFIED: SpeakerId = SpeakerId(NonZeroU64::new(1).unwrap());

    pub fn new(value: u64) -> Option<Self> {
        NonZeroU64::new(value).map(Self)
    }

    pub fn value(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for SpeakerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Мовець {}", self.0.get())
    }
}

/// A span of text with an identified language.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LanguageSpan {
    pub code: String, // BCP-47, e.g. "uk"
    pub start: EventTime,
    pub end: EventTime,
    pub confidence: Confidence,
}

/// A recognition segment: one contiguous piece of transcript.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub id: VersionedId,
    pub text: String,
    pub normalized: Option<String>,
    pub start: EventTime,
    pub end: EventTime,
    pub confidence: Confidence,
    pub words: Vec<Word>,
    pub speaker: Option<SpeakerId>,
    pub language: Option<LanguageSpan>,
    pub uncertain: bool,
    pub unspeakable: bool, // "[нерозбірливо]" marker
}

impl Segment {
    pub fn new(
        text: impl Into<String>,
        start: EventTime,
        end: EventTime,
        confidence: Confidence,
    ) -> Self {
        Self {
            id: VersionedId::default(),
            text: text.into(),
            normalized: None,
            start,
            end,
            confidence,
            words: Vec::new(),
            speaker: None,
            language: None,
            uncertain: false,
            unspeakable: false,
        }
    }
}

/// A full recognition result for one media input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: JobId,
    pub media: MediaInfo,
    pub model: ModelId,
    pub created: DateTime<Utc>,
    pub segments: Vec<Segment>,
    pub language: Option<String>,
    pub duration_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub peak_rss_mb: Option<f64>,
    pub peak_vram_mb: Option<f64>,
}

impl Job {
    pub fn new(media: MediaInfo, model: ModelId) -> Self {
        Self {
            id: JobId::new(),
            media,
            model,
            created: Utc::now(),
            segments: Vec::new(),
            language: None,
            duration_secs: None,
            rtf: None,
            peak_rss_mb: None,
            peak_vram_mb: None,
        }
    }
}

/// Model provenance recorded at load time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProvenance {
    pub model: ModelId,
    pub backend: String,
    pub device: String,
    pub compute: String,
    pub loaded_at: DateTime<Utc>,
    pub sha256: Option<String>,
}

/// Typed domain errors. No audio/text payloads are logged by default.
#[derive(Debug, Error)]
pub enum DomainError {
    #[error("invalid audio time: {0}")]
    InvalidAudioTime(String),
    #[error("confidence error: {0}")]
    Confidence(#[from] ConfidenceError),
    #[error("segment boundary error: {0}")]
    SegmentBoundary(String),
    #[error("model not loaded: {0}")]
    ModelNotLoaded(String),
    #[error("provenance error: {0}")]
    Provenance(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("utf8: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    #[error("uuid: {0}")]
    Uuid(#[from] uuid::Error),
    #[error("unsupported: {0}")]
    Unsupported(String),
}

pub type DomainResult<T> = Result<T, DomainError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versioned_id_display_and_default() {
        let id = VersionedId::new(2, 3);
        assert!(id.major == 2 && id.minor == 3);
        let s = id.to_string();
        assert!(s.starts_with("uv:2.3:"));
        let default = VersionedId::default();
        assert_eq!(default.major, 1);
        assert_eq!(default.minor, 0);
    }

    #[test]
    fn audio_time_conversions() {
        let t = AudioTime::new(44100, 44100);
        assert!((t.as_seconds_f64() - 1.0).abs() < 1e-9);
        let et = t.to_event_time();
        assert!((et.as_seconds_f64() - 1.0).abs() < 1e-9);
        let frac = EventTime::from_seconds_f64(1.5);
        assert_eq!(frac.secs, 1);
        assert_eq!(frac.nanos, 500_000_000);
    }

    #[test]
    fn confidence_range() {
        assert!(Confidence::new(0.5).is_ok());
        assert!(Confidence::new(1.0).is_ok());
        assert!(Confidence::new(0.0).is_ok());
        assert!(Confidence::new(-0.1).is_err());
        assert!(Confidence::new(1.1).is_err());
        assert!(Confidence::new(f64::NAN).is_err());
    }

    #[test]
    fn speaker_display_ukrainian() {
        let s = SpeakerId::new(7).unwrap();
        assert_eq!(s.to_string(), "Мовець 7");
        assert_eq!(SpeakerId::UNSPECIFIED.value(), 1);
    }

    #[test]
    fn job_defaults() {
        let job = Job::new(
            MediaInfo::new("sample.wav"),
            ModelId::new("whisper-tiny", "en"),
        );
        assert!(job.segments.is_empty());
        assert!(job.language.is_none());
        assert!(job.rtf.is_none());
        assert!(!job.id.to_string().is_empty());
    }
}
