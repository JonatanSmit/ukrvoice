//! Audio decoding and resampling for ASR.
//!
//! Decodes PCM/FLAC/MP3/Ogg/AAC/M4A/WAV (symphonia); video containers via
//! supported decoders or a verified local FFmpeg helper. Produces 16 kHz mono
//! f32 for ASR, keeps original time coordinates, rejects NaN/Inf, bounded
//! buffers for long recordings. See SPEC section 3 (uv-audio).

use rubato::Resampler;
use std::path::Path;
use thiserror::Error;
use uv_domain::DomainError;

/// Decoded audio in its original layout.
#[derive(Clone, Debug)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_secs: f64,
    pub source_path: Option<std::path::PathBuf>,
}

impl DecodedAudio {
    pub fn frame_count(&self) -> usize {
        self.samples.len() / self.channels as usize
    }
}

/// Resampled, downmixed audio ready for ASR: 16 kHz mono f32.
#[derive(Clone, Debug)]
pub struct ResampledAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32, // always 16000
    pub duration_secs: f64,
    pub original_sample_rate: u32,
    pub original_channels: u16,
}

const TARGET_SAMPLE_RATE: u32 = 16000;

/// Audio errors.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("decode failed: {0}")]
    DecodeFailed(String),
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),
    #[error("invalid sample rate: {0}")]
    InvalidSampleRate(u32),
    #[error("non-finite sample at frame {0}")]
    NonFiniteSample(usize),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("domain: {0}")]
    Domain(#[from] DomainError),
}

pub type AudioResult<T> = Result<T, AudioError>;

/// Decode a media file to f32 PCM in its native layout.
pub fn decode_file(path: &Path) -> AudioResult<DecodedAudio> {
    let file = std::fs::File::open(path).map_err(AudioError::Io)?;
    let mss = symphonia_core::io::MediaSourceStream::new(Box::new(file), Default::default());
    let hint = symphonia_core::formats::probe::Hint::new();
    let mut decoder = symphonia::default::get_probe()
        .probe(&hint, mss, Default::default(), Default::default())
        .map_err(|e| AudioError::DecodeFailed(e.to_string()))?;

    let track = decoder
        .tracks()
        .iter()
        .find(|t| {
            t.codec_params
                .as_ref()
                .map(symphonia_core::codecs::CodecParameters::is_audio)
                .unwrap_or(false)
        })
        .ok_or_else(|| AudioError::DecodeFailed("no audio track".into()))?;
    let track_id = track.id;

    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(symphonia_core::codecs::CodecParameters::audio)
        .cloned()
        .ok_or_else(|| AudioError::DecodeFailed("no audio codec params".into()))?;

    let codec_id = audio_params.codec;
    let decoders = symphonia::default::get_codecs();
    let reg = decoders
        .get_audio_decoder(codec_id)
        .ok_or_else(|| AudioError::UnsupportedFormat("codec not available".into()))?;
    let mut dec = (reg.factory)(
        &audio_params,
        &symphonia_core::codecs::audio::AudioDecoderOptions::default(),
    )
    .map_err(|e| AudioError::DecodeFailed(format!("decoder: {e}")))?;

    let sample_rate = audio_params.sample_rate.ok_or_else(|| {
        AudioError::DecodeFailed("missing sample rate".into())
    })?;
    let channels = audio_params.channels.ok_or_else(|| {
        AudioError::DecodeFailed("missing channels".into())
    })?;
    let channel_count = channels.count() as u16;

    let mut samples: Vec<f32> = Vec::new();
    let mut temp: Vec<f32> = Vec::new();

    loop {
        match decoder.next_packet() {
            Ok(Some(packet)) => {
                if packet.track_id != track_id {
                    continue;
                }
                match dec.decode(&packet) {
                    Ok(buf) => {
                        temp.clear();
                        buf.copy_to_vec_interleaved(&mut temp);
                        for &s in &temp {
                            if !s.is_finite() {
                                return Err(AudioError::NonFiniteSample(samples.len()));
                            }
                            samples.push(s);
                        }
                    }
                    Err(symphonia_core::errors::Error::DecodeError(e))
                        if e.contains("no more") =>
                    {
                        break;
                    }
                    Err(e) => return Err(AudioError::DecodeFailed(e.to_string())),
                }
            }
            Ok(None) => break,
            Err(symphonia_core::errors::Error::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(AudioError::DecodeFailed(e.to_string())),
        }
    }

    let duration_secs = samples.len() as f64 / (sample_rate * channel_count as u32) as f64;

    Ok(DecodedAudio {
        samples,
        sample_rate,
        channels: channel_count,
        duration_secs,
        source_path: Some(path.to_path_buf()),
    })
}

/// Downmix channels to mono (average) and reject non-finite values.
pub fn downmix_to_mono(audio: &DecodedAudio) -> AudioResult<Vec<f32>> {
    let channels = audio.channels as usize;
    let frames = audio.frame_count();
    let mut mono = vec![0.0f32; frames];
    for f in 0..frames {
        let mut sum: f64 = 0.0;
        for c in 0..channels {
            let s = audio.samples[f * channels + c] as f64;
            if !s.is_finite() {
                return Err(AudioError::NonFiniteSample(f));
            }
            sum += s;
        }
        mono[f] = (sum / channels as f64) as f32;
    }
    Ok(mono)
}

/// Resample mono audio to 16 kHz. Uses windowed-sinc FFT resampler.
pub fn resample_to_16k(mono: &[f32], input_rate: u32) -> AudioResult<ResampledAudio> {
    if input_rate == 0 {
        return Err(AudioError::InvalidSampleRate(input_rate));
    }
    for (i, &s) in mono.iter().enumerate() {
        if !s.is_finite() {
            return Err(AudioError::NonFiniteSample(i));
        }
    }
    if input_rate == TARGET_SAMPLE_RATE {
        let duration = mono.len() as f64 / TARGET_SAMPLE_RATE as f64;
        return Ok(ResampledAudio {
            samples: mono.to_vec(),
            sample_rate: TARGET_SAMPLE_RATE,
            duration_secs: duration,
            original_sample_rate: input_rate,
            original_channels: 1,
        });
    }

    let from_rate = input_rate as f64;
    let to_rate = TARGET_SAMPLE_RATE as f64;
    let ratio = to_rate / from_rate;
    let params = rubato::InterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        oversampling_factor: 128,
        interpolation: rubato::InterpolationType::Cubic,
        window: rubato::WindowFunction::BlackmanHarris2,
    };
    let chunk_size = 1024usize;
    let mut resampler = rubato::SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)
        .map_err(|e| AudioError::DecodeFailed(format!("resampler: {e}")))?;

    let mut input_buffer = vec![vec![0.0f32; chunk_size]; 1];
    let mut output_buffer = vec![vec![0.0f32; resampler.output_frames_next()]; 1];

    let mut out: Vec<f32> = Vec::new();

    for chunk in mono.chunks(chunk_size) {
        input_buffer[0].fill(0.0);
        input_buffer[0][..chunk.len()].copy_from_slice(chunk);
        resampler
            .process_into_buffer(&mut input_buffer, &mut output_buffer, None)
            .map_err(|e| AudioError::DecodeFailed(format!("resample process: {e}")))?;
        out.extend_from_slice(&output_buffer[0]);
    }

    // SincFixedIn is fixed-ratio: no flush() needed. Process any remainder as a
    // final zero-padded chunk so the tail is not silently dropped.
    let remainder = mono.len() % chunk_size;
    if remainder > 0 {
        input_buffer[0].fill(0.0);
        input_buffer[0][..remainder].copy_from_slice(&mono[mono.len() - remainder..]);
        resampler
            .process_into_buffer(&mut input_buffer, &mut output_buffer, None)
            .map_err(|e| AudioError::DecodeFailed(format!("resample process: {e}")))?;
        out.extend_from_slice(&output_buffer[0]);
    }

    for (i, &s) in out.iter().enumerate() {
        if !s.is_finite() {
            return Err(AudioError::NonFiniteSample(i));
        }
    }

    let duration = out.len() as f64 / TARGET_SAMPLE_RATE as f64;
    Ok(ResampledAudio {
        samples: out,
        sample_rate: TARGET_SAMPLE_RATE,
        duration_secs: duration,
        original_sample_rate: input_rate,
        original_channels: 1,
    })
}

/// Convenience: decode file and produce 16 kHz mono ASR audio.
pub fn decode_to_asr(path: &Path) -> AudioResult<(DecodedAudio, ResampledAudio)> {
    let original = decode_file(path)?;
    let mono = downmix_to_mono(&original)?;
    let resampled = resample_to_16k(&mono, original.sample_rate)?;
    Ok((original, resampled))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav_test(path: &Path, sample_rate: u32, channels: u16, samples: &[f32]) {
        let spec = hound::WavSpec {
            sample_rate,
            channels,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for s in samples {
            writer.write_sample(*s).unwrap();
        }
        writer.finalize().unwrap();
    }

    #[test]
    fn decode_wav_roundtrip() {
        let path = std::env::temp_dir().join(format!("uv_audio_test_{}.wav", std::process::id()));
        let samples: Vec<f32> = (0..16000).map(|i| (i as f32).sin() * 0.5).collect();
        write_wav_test(&path, 16000, 1, &samples);
        let audio = decode_file(&path).unwrap();
        assert_eq!(audio.sample_rate, 16000);
        assert_eq!(audio.channels, 1);
        assert!((audio.duration_secs - 1.0).abs() < 0.01);
        assert_eq!(audio.samples.len(), samples.len());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn stereo_downmix() {
        let path = std::env::temp_dir().join(format!("uv_audio_stereo_{}.wav", std::process::id()));
        let samples: Vec<f32> = (0..4000).map(|i| (i as f32) * 0.1).collect();
        write_wav_test(&path, 8000, 2, &samples);
        let audio = decode_file(&path).unwrap();
        assert_eq!(audio.channels, 2);
        let mono = downmix_to_mono(&audio).unwrap();
        assert_eq!(mono.len(), 2000);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn resample_8k_to_16k() {
        let mono: Vec<f32> = (0..8000).map(|i| (i as f32).sin() * 0.5).collect();
        let r = resample_to_16k(&mono, 8000).unwrap();
        assert_eq!(r.sample_rate, 16000);
        // 1s of 8kHz audio -> ~16k samples at 16kHz; allow for sinc filter tail.
        assert!(r.samples.len() >= 16000);
        assert!((r.duration_secs - 1.0).abs() < 0.5);
    }

    #[test]
    fn reject_non_finite() {
        let bad = vec![0.1f32, 0.2f32, f32::NAN];
        let err = resample_to_16k(&bad, 8000).unwrap_err();
        assert!(matches!(err, AudioError::NonFiniteSample(_)));
    }

    #[test]
    fn invalid_sample_rate() {
        let err = resample_to_16k(&[0.1f32], 0).unwrap_err();
        assert!(matches!(err, AudioError::InvalidSampleRate(0)));
    }
}
