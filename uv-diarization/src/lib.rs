//! Speaker diarization: VAD + speaker embeddings + clustering.
//!
//! Optional actual offline model (license and source verified). Labels like
//! "Мовець 1", renamable by the user, simultaneous speakers supported.
//! Never guesses identity/gender/emotion; never replaces real separation
//! with simple turn-taking. If unavailable — explicit HOLD state with a
//! single "unspecified speaker". See SPEC section 3 (uv-diarization).

use uv_domain::{EventTime, SpeakerId};

/// State of the diarization backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiarizationState {
    /// Real offline backend available and initialized.
    Available,
    /// No backend: explicit HOLD. All audio attributed to one speaker.
    HoldUnspecified,
}

/// A speaker segment with an opaque label.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeakerSegment {
    pub start: EventTime,
    pub end: EventTime,
    pub speaker: SpeakerId,
    pub label: String, // e.g. "Мовець 1", user-renamable
    pub confidence: f64,
}

/// Diarization result.
#[derive(Clone, Debug, PartialEq)]
pub struct DiarizationResult {
    pub state: DiarizationState,
    pub segments: Vec<SpeakerSegment>,
    pub note: Option<String>,
}

impl DiarizationResult {
    /// Single unspecified speaker for the whole audio — the HOLD fallback.
    pub fn unspecified(start: EventTime, end: EventTime) -> Self {
        Self {
            state: DiarizationState::HoldUnspecified,
            segments: vec![SpeakerSegment {
                start,
                end,
                speaker: SpeakerId::UNSPECIFIED,
                label: "Мовець 1".into(),
                confidence: 1.0,
            }],
            note: Some(
                "діаризація недоступна: один невизначений мовець (HOLD)".into(),
            ),
        }
    }
}

/// Diarization backend: real model or HOLD.
pub trait Diarizer: Send + Sync {
    fn state(&self) -> DiarizationState;
    fn diarize(
        &self,
        _samples: &[f32],
        _sample_rate: u32,
    ) -> DiarizationResult;
}

/// Stub diarizer: no real backend → HOLD with one unspecified speaker.
pub struct HoldDiarizer;

impl HoldDiarizer {
    pub fn new() -> Self {
        Self
    }
}

impl Default for HoldDiarizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Diarizer for HoldDiarizer {
    fn state(&self) -> DiarizationState {
        DiarizationState::HoldUnspecified
    }

    fn diarize(&self, samples: &[f32], sample_rate: u32) -> DiarizationResult {
        let duration = samples.len() as f64 / sample_rate.max(1) as f64;
        DiarizationResult::unspecified(
            EventTime { secs: 0, nanos: 0 },
            EventTime::from_seconds_f64(duration),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_result_is_one_unspecified_speaker() {
        let d = HoldDiarizer;
        assert_eq!(d.state(), DiarizationState::HoldUnspecified);
        let res = d.diarize(&[0.0f32; 16000], 16000);
        assert_eq!(res.state, DiarizationState::HoldUnspecified);
        assert_eq!(res.segments.len(), 1);
        assert_eq!(res.segments[0].speaker, SpeakerId::UNSPECIFIED);
        assert_eq!(res.segments[0].label, "Мовець 1");
        assert!(res.note.is_some());
    }

    #[test]
    fn unspecified_constructor() {
        let r = DiarizationResult::unspecified(
            EventTime { secs: 0, nanos: 0 },
            EventTime::from_seconds_f64(5.5),
        );
        assert_eq!(r.segments[0].end.as_seconds_f64(), 5.5);
    }
}
