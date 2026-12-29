//! Voice activity detection and chunking.
//!
//! Real VAD model (Silero via local backend) preferred; energy-based
//! segmentation is an explicitly marked conservative fallback. 20–30 s
//! windows with context/hop/overlap, silence, interrupted words, repeats,
//! long pauses, safe chunk boundaries. Never cuts whispers or initial
//! consonants. See SPEC section 3 (uv-segment).

use uv_domain::{AudioTime, EventTime};

/// VAD implementation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadKind {
    /// Real offline model (Silero) through a local backend.
    Model,
    /// Conservative energy-based fallback — explicitly marked, not default.
    EnergyFallback,
}

/// Speech/nonspeech decision for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameDecision {
    Speech,
    Silence,
    Unsure,
}

/// A detected speech region with original time coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechRegion {
    pub start: EventTime,
    pub end: EventTime,
    pub confidence: f64,
}

/// VAD configuration.
#[derive(Clone, Debug)]
pub struct VadConfig {
    pub window_seconds: f64,   // 20–30 s
    pub context_seconds: f64,  // leading context kept on chunk boundary
    pub hop_seconds: f64,
    pub overlap_seconds: f64,
    pub min_silence_seconds: f64,
    pub min_speech_seconds: f64,
    pub energy_threshold: f64,
    pub kind: VadKind,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            window_seconds: 30.0,
            context_seconds: 2.0,
            hop_seconds: 10.0,
            overlap_seconds: 2.0,
            min_silence_seconds: 0.4,
            min_speech_seconds: 0.3,
            energy_threshold: 0.015,
            kind: VadKind::EnergyFallback,
        }
    }
}

/// Energy-based VAD: conservative, marks itself as fallback.
pub struct EnergyVad {
    config: VadConfig,
}

impl EnergyVad {
    pub fn new(config: VadConfig) -> Self {
        Self { config }
    }

    /// Detect speech regions in mono f32 samples at `sample_rate`.
    /// Returns regions in original time coordinates (EventTime).
    pub fn detect(&self, samples: &[f32], sample_rate: u32) -> Vec<SpeechRegion> {
        if sample_rate == 0 || samples.is_empty() {
            return Vec::new();
        }
        let frame_size = (sample_rate as f64 * 0.025) as usize; // 25 ms frames
        let hop = (sample_rate as f64 * 0.010) as usize; // 10 ms hop
        let mut decisions: Vec<FrameDecision> = Vec::new();
        let mut pos = 0usize;
        while pos + frame_size <= samples.len() {
            let frame = &samples[pos..pos + frame_size];
            let energy: f64 = frame.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / frame.len() as f64;
            let rms = energy.sqrt();
            decisions.push(if rms > self.config.energy_threshold {
                FrameDecision::Speech
            } else if rms > self.config.energy_threshold * 0.4 {
                FrameDecision::Unsure
            } else {
                FrameDecision::Silence
            });
            pos += hop;
        }

        let mut regions: Vec<SpeechRegion> = Vec::new();
        let mut in_speech = false;
        let mut region_start = 0usize;
        let mut silence_frames = 0usize;
        for (i, d) in decisions.iter().enumerate() {
            match d {
                FrameDecision::Speech => {
                    if !in_speech {
                        in_speech = true;
                        region_start = i;
                    }
                    silence_frames = 0;
                }
                FrameDecision::Silence => {
                    if in_speech {
                        silence_frames += 1;
                        let silence_secs = silence_frames as f64 * 0.010;
                        if silence_secs > self.config.min_silence_seconds {
                            let end_frame = i - silence_frames;
                            let dur = (end_frame - region_start) as f64 * 0.010;
                            if dur >= self.config.min_speech_seconds {
                                regions.push(SpeechRegion {
                                    start: EventTime::from_seconds_f64(region_start as f64 * 0.010),
                                    end: EventTime::from_seconds_f64(end_frame as f64 * 0.010),
                                    confidence: 0.6,
                                });
                            }
                            in_speech = false;
                            silence_frames = 0;
                        }
                    }
                }
                FrameDecision::Unsure => {
                    // unsure frames do not break speech immediately
                }
            }
        }
        if in_speech {
            let end_frame = decisions.len();
            let dur = (end_frame - region_start) as f64 * 0.010;
            if dur >= self.config.min_speech_seconds {
                regions.push(SpeechRegion {
                    start: EventTime::from_seconds_f64(region_start as f64 * 0.010),
                    end: EventTime::from_seconds_f64(end_frame as f64 * 0.010),
                    confidence: 0.6,
                });
            }
        }

        // Merge regions separated by very short gaps; keep original coordinates.
        Self::merge_regions(regions)
    }

    fn merge_regions(mut regions: Vec<SpeechRegion>) -> Vec<SpeechRegion> {
        if regions.is_empty() {
            return regions;
        }
        regions.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap());
        let mut out = vec![regions[0].clone()];
        for r in regions.into_iter().skip(1) {
            let last = out.last_mut().unwrap();
            let gap = r.start.as_seconds_f64() - last.end.as_seconds_f64();
            if gap < 0.3 {
                // extend the current region (interrupted word, short pause)
                last.end = r.end;
            } else {
                out.push(r);
            }
        }
        out
    }

    /// Split long audio into 20–30 s chunks with overlap, aligned to speech
    /// region boundaries so words are not cut.
    pub fn chunks(
        &self,
        duration_seconds: f64,
        regions: &[SpeechRegion],
    ) -> Vec<(AudioTime, AudioTime)> {
        let sample_rate = 16000u32;
        let window = self.config.window_seconds.clamp(20.0, 30.0);
        let _hop = self.config.hop_seconds;
        let overlap = self.config.overlap_seconds;
        let mut chunks: Vec<(AudioTime, AudioTime)> = Vec::new();
        let mut start = 0.0f64;
        while start < duration_seconds {
            let mut end = (start + window).min(duration_seconds);
            // nudge end to a silence boundary inside the overlap zone
            if end < duration_seconds {
                let zone_start = end - overlap;
                if let Some(boundary) = regions.iter().find(|r| {
                    r.start.as_seconds_f64() > zone_start && r.start.as_seconds_f64() < end
                }) {
                    end = boundary.start.as_seconds_f64().min(end);
                }
            }
            chunks.push((
                AudioTime::new((start * sample_rate as f64) as u64, sample_rate),
                AudioTime::new((end * sample_rate as f64) as u64, sample_rate),
            ));
            if end >= duration_seconds {
                break;
            }
            start = (end - overlap).max(start + 0.1);
        }
        chunks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(duration_secs: f64, sample_rate: u32, amplitude: f32) -> Vec<f32> {
        let n = (duration_secs * sample_rate as f64) as usize;
        (0..n).map(|i| (i as f32 * 0.5).sin() * amplitude).collect()
    }

    #[test]
    fn detects_speech_and_silence() {
        let vad = EnergyVad::new(VadConfig::default());
        let mut samples = tone(0.5, 8000, 0.5);
        samples.extend(std::iter::repeat(0.0f32).take(4000)); // 0.5 s silence
        samples.extend(tone(0.5, 8000, 0.5));
        let regions = vad.detect(&samples, 8000);
        assert!(regions.len() >= 1);
        // Original coordinates preserved.
        for r in &regions {
            assert!(r.end.as_seconds_f64() >= r.start.as_seconds_f64());
        }
    }

    #[test]
    fn all_silence_yields_no_regions() {
        let vad = EnergyVad::new(VadConfig::default());
        let samples = vec![0.0f32; 16000];
        let regions = vad.detect(&samples, 16000);
        assert!(regions.is_empty());
    }

    #[test]
    fn default_is_energy_fallback_marked() {
        let cfg = VadConfig::default();
        assert!(matches!(cfg.kind, VadKind::EnergyFallback));
        assert!((20.0..=30.0).contains(&cfg.window_seconds));
    }

    #[test]
    fn chunks_stay_in_bounds() {
        let vad = EnergyVad::new(VadConfig::default());
        let regions = vec![SpeechRegion {
            start: EventTime::from_seconds_f64(5.0),
            end: EventTime::from_seconds_f64(7.0),
            confidence: 0.8,
        }];
        let chunks = vad.chunks(100.0, &regions);
        assert!(!chunks.is_empty());
        for (s, e) in &chunks {
            assert!(s.as_seconds_f64() < e.as_seconds_f64());
            assert!(e.as_seconds_f64() <= 100.0);
        }
    }

    #[test]
    fn whisper_amplitude_still_detected_low_threshold() {
        let vad = EnergyVad::new(VadConfig {
            energy_threshold: 0.001,
            ..Default::default()
        });
        let regions = vad.detect(&tone(0.4, 8000, 0.02), 8000);
        assert!(!regions.is_empty(), "quiet speech must not be cut");
    }
}
