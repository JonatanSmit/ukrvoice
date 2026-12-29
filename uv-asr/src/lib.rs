//! Automatic speech recognition contracts and backends.
//!
//! Trait Recognizer / ModelBackend, ModelInfo, LoadOptions, DecodeOptions,
//! SegmentHypothesis, timestamps, cancellation, partial updates. Real local
//! backend (Candle Whisper, CPU first; CUDA via driver-only cudarc later)
//! is behind the `candle-backend` feature. Mock exists only in tests.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use thiserror::Error;
use uv_domain::{Confidence, DomainError, EventTime, JobId, LanguageSpan, Segment, SpeakerId, Word};

use serde::{Deserialize, Serialize};

// ---- Backend device ----

/// Backend device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    Cpu,
    Cuda,
    Vulkan,
    Auto,
}

impl Default for Device {
    fn default() -> Self {
        Device::Auto
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Device::Cpu => write!(f, "cpu"),
            Device::Cuda => write!(f, "cuda"),
            Device::Vulkan => write!(f, "vulkan"),
            Device::Auto => write!(f, "auto"),
        }
    }
}

/// Task: transcribe (same language) or translate (to English).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AsrTask {
    Transcribe,
    Translate,
}

impl Default for AsrTask {
    fn default() -> Self {
        AsrTask::Transcribe
    }
}

impl fmt::Display for AsrTask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AsrTask::Transcribe => write!(f, "transcribe"),
            AsrTask::Translate => write!(f, "translate"),
        }
    }
}

/// Options for loading a model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadOptions {
    pub model_path: std::path::PathBuf,
    pub device: Device,
    pub num_threads: Option<usize>,
    pub compute: String, // e.g. "fp16", "q5_1", "q8_0"
    pub language: Option<String>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            model_path: std::path::PathBuf::new(),
            device: Device::Auto,
            num_threads: None,
            compute: "fp16".into(),
            language: Some("uk".into()),
        }
    }
}

/// Options for one decode run.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecodeOptions {
    pub language: String,              // "uk" per SPEC, never "ua"
    pub task: AsrTask,                 // transcribe, translation=false
    pub temperature: f64,
    pub beam_size: usize,
    pub best_of: usize,
    pub no_speech_threshold: f64,
    pub vad_filter: bool,
    pub chunk_seconds: f64,
    pub return_alternatives: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            language: "uk".into(),
            task: AsrTask::Transcribe,
            temperature: 0.0,
            beam_size: 1,
            best_of: 1,
            no_speech_threshold: 0.6,
            vad_filter: true,
            chunk_seconds: 30.0,
            return_alternatives: false,
        }
    }
}

/// Information about a loaded model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub version: String,
    pub backend: String,
    pub device: String,
    pub languages: Vec<String>,
    pub multilingual: bool,
    pub provenance: uv_domain::ModelId,
}

/// One segment hypothesis from the decoder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SegmentHypothesis {
    pub id: uv_domain::VersionedId,
    pub text: String,
    pub normalized: Option<String>,
    pub start: EventTime,
    pub end: EventTime,
    pub confidence: Confidence,
    pub words: Vec<Word>,
    pub speaker: Option<SpeakerId>,
    pub language: Option<LanguageSpan>,
    pub alternatives: Vec<String>,
    pub unspeakable: bool,
    pub unfinished: bool,
}

/// Partial decode update (streaming/dictation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartialUpdate {
    pub segment_id: uv_domain::VersionedId,
    pub text: String,
    pub is_final: bool,
    pub start: Option<EventTime>,
}

/// Progress callback for long decodes.
pub type ProgressFn = Box<dyn Fn(f32) + Send + Sync>;

/// ASR errors. Production backend never invents text.
#[derive(Debug, Error)]
pub enum AsrError {
    #[error("backend not available: {0}")]
    BackendUnavailable(String),
    #[error("model not loaded: {0}")]
    ModelNotLoaded(String),
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("decode failed: {0}")]
    DecodeFailed(String),
    #[error("cancelled")]
    Cancelled,
    #[error("invalid audio: {0}")]
    InvalidAudio(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("domain: {0}")]
    Domain(#[from] DomainError),
    #[error("candle: {0}")]
    Candle(#[from] candle_core::Error),
}

pub type AsrResult<T> = Result<T, AsrError>;

/// Recognition backend: real offline inference, mock only in tests.
pub trait ModelBackend: Send + Sync {
    fn info(&self) -> ModelInfo;
    fn load(&mut self, options: LoadOptions) -> AsrResult<()>;
    fn is_loaded(&self) -> bool;
    fn decode(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        options: DecodeOptions,
        progress: Option<ProgressFn>,
    ) -> AsrResult<Vec<SegmentHypothesis>>;
    fn cancel(&self);
    fn is_cancelled(&self) -> bool;
}

/// High-level recognizer: manages one backend, cancellation token, job id.
pub struct Recognizer {
    backend: Box<dyn ModelBackend>,
    cancelled: Arc<AtomicBool>,
    job_id: JobId,
}

impl Recognizer {
    pub fn new(backend: Box<dyn ModelBackend>) -> Self {
        Self {
            backend,
            cancelled: Arc::new(AtomicBool::new(false)),
            job_id: JobId::new(),
        }
    }

    pub fn job_id(&self) -> JobId {
        self.job_id
    }

    pub fn info(&self) -> ModelInfo {
        self.backend.info()
    }

    pub fn load(&mut self, options: LoadOptions) -> AsrResult<()> {
        self.cancelled.store(false, Ordering::SeqCst);
        self.backend.load(options)
    }

    pub fn decode(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        options: DecodeOptions,
        progress: Option<ProgressFn>,
    ) -> AsrResult<Vec<SegmentHypothesis>> {
        self.cancelled.store(false, Ordering::SeqCst);
        let result = self.backend.decode(samples, sample_rate, options, progress);
        if self.backend.is_cancelled() {
            return Err(AsrError::Cancelled);
        }
        result
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.backend.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst) || self.backend.is_cancelled()
    }
}

/// Convert segment hypotheses into domain Segments.
pub fn to_domain_segments(hyps: Vec<SegmentHypothesis>) -> Vec<Segment> {
    hyps.into_iter()
        .map(|h| Segment {
            id: h.id,
            text: h.text,
            normalized: h.normalized,
            start: h.start,
            end: h.end,
            confidence: h.confidence,
            words: h.words,
            speaker: h.speaker,
            language: h.language,
            uncertain: h.confidence.value() < 0.7,
            unspeakable: h.unspeakable,
        })
        .collect()
}

// ---- Mock backend (tests only) ----

#[cfg(any(test, feature = "mock-backend"))]
pub mod mock {
    use super::*;

    /// Deterministic mock: splits input into fixed segments. Never used for
    /// benchmarks or production output (SPEC: mock only in tests).
    pub struct MockBackend {
        pub info: ModelInfo,
        pub loaded: bool,
        pub cancelled: std::sync::atomic::AtomicBool,
    }

    impl MockBackend {
        pub fn new() -> Self {
            Self {
                info: ModelInfo {
                    name: "mock-whisper".into(),
                    version: "0.0.0-test".into(),
                    backend: "mock".into(),
                    device: "cpu".into(),
                    languages: vec!["uk".into()],
                    multilingual: true,
                    provenance: uv_domain::ModelId::new("mock", "test"),
                },
                loaded: false,
                cancelled: std::sync::atomic::AtomicBool::new(false),
            }
        }
    }

    impl Default for MockBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ModelBackend for MockBackend {
        fn info(&self) -> ModelInfo {
            self.info.clone()
        }

        fn load(&mut self, _options: LoadOptions) -> AsrResult<()> {
            self.loaded = true;
            Ok(())
        }

        fn is_loaded(&self) -> bool {
            self.loaded
        }

        fn decode(
            &mut self,
            _samples: &[f32],
            _sample_rate: u32,
            options: DecodeOptions,
            _progress: Option<ProgressFn>,
        ) -> AsrResult<Vec<SegmentHypothesis>> {
            if !self.loaded {
                return Err(AsrError::ModelNotLoaded("mock".into()));
            }
            if self.cancelled.load(Ordering::SeqCst) {
                return Err(AsrError::Cancelled);
            }
            // Deterministic Ukrainian transcript for tests.
            let text = "привіт світ";
            let start = EventTime { secs: 0, nanos: 0 };
            let end = EventTime { secs: 2, nanos: 0 };
            let conf = Confidence::new(0.95).unwrap();
            Ok(vec![SegmentHypothesis {
                id: uv_domain::VersionedId::default(),
                text: text.into(),
                normalized: Some(text.into()),
                start,
                end,
                confidence: conf,
                words: vec![
                    Word::new("привіт", start, end, conf),
                    Word::new("світ", start, end, conf),
                ],
                speaker: None,
                language: Some(LanguageSpan {
                    code: options.language.clone(),
                    start,
                    end,
                    confidence: conf,
                }),
                alternatives: Vec::new(),
                unspeakable: false,
                unfinished: false,
            }])
        }

        fn cancel(&self) {
            self.cancelled.store(true, Ordering::SeqCst);
        }

        fn is_cancelled(&self) -> bool {
            self.cancelled.load(Ordering::SeqCst)
        }
    }
}

// ---- Candle backend (real implementation) ----

#[cfg(feature = "candle-backend")]
pub mod candle_backend;

#[cfg(feature = "candle-backend")]
pub mod tokenizer;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_are_ukrainian() {
        let o = DecodeOptions::default();
        assert_eq!(o.language, "uk");
        assert_eq!(o.task, AsrTask::Transcribe);
    }

    #[test]
    fn mock_transcript_deterministic() {
        let mut backend = mock::MockBackend::new();
        let options = LoadOptions::default();
        backend.load(options).unwrap();
        let samples: Vec<f32> = vec![0.0; 16000];
        let hyps = backend
            .decode(&samples, 16000, DecodeOptions::default(), None)
            .unwrap();
        assert_eq!(hyps.len(), 1);
        assert_eq!(hyps[0].text, "привіт світ");
        assert_eq!(hyps[0].words.len(), 2);
        assert!(!hyps[0].unspeakable);
    }

    #[test]
    fn decode_before_load_errors() {
        let mut backend = mock::MockBackend::new();
        let samples: Vec<f32> = vec![0.0; 16000];
        let err = backend
            .decode(&samples, 16000, DecodeOptions::default(), None)
            .unwrap_err();
        assert!(matches!(err, AsrError::ModelNotLoaded(_)));
    }

    #[test]
    fn recognizer_cancellation() {
        let mut rec = Recognizer::new(Box::new(mock::MockBackend::new()));
        rec.load(LoadOptions::default()).unwrap();
        rec.cancel();
        assert!(rec.is_cancelled());
    }

    #[test]
    fn to_domain_segments_marks_uncertain() {
        let hyp = SegmentHypothesis {
            id: uv_domain::VersionedId::default(),
            text: "х".into(),
            normalized: None,
            start: EventTime { secs: 0, nanos: 0 },
            end: EventTime { secs: 1, nanos: 0 },
            confidence: Confidence::new(0.1).unwrap(),
            words: Vec::new(),
            speaker: None,
            language: None,
            alternatives: Vec::new(),
            unspeakable: false,
            unfinished: false,
        };
        let segs = to_domain_segments(vec![hyp]);
        assert!(segs[0].uncertain);
    }

    #[test]
    fn model_info_default_ukrainian() {
        let m = mock::MockBackend::new();
        assert!(m.info.languages.contains(&"uk".into()));
        assert!(m.info.multilingual);
    }
}
