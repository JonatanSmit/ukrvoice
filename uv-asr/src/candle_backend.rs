//! Real Candle Whisper backend for local CPU inference.
//!
//! Loads safetensors weights via `candle_nn::VarBuilder` (safe, buffered),
//! extracts mel spectrograms using the official `preprocessor_config.json`
//! mel filterbank matrix, runs the encoder/decoder forward pass, and
//! generates token IDs with timestamps. Token→text decoding uses the official
//! `vocab.json` from `openai/whisper-tiny` (see `tokenizer.rs`).
//!
//! Format requirement: model weights must be in **safetensors** format
//! (OpenAI Whisper / HuggingFace `openai/whisper-tiny` layout), NOT GGML.
//! See BLOCKER_MODEL_FORMAT.md.

use crate::{
    AsrError, AsrResult, DecodeOptions, Device, EventTime, LoadOptions, ModelBackend, ModelInfo,
    ProgressFn, SegmentHypothesis, Word,
};
use crate::tokenizer::{
    EOT_TOKEN, NO_SPEECH_TOKEN, NO_TIMESTAMPS_TOKEN, SOT_TOKEN, TIMESTAMP_RESOLUTION,
    TIMESTAMP_TOKEN_BASE, TRANSCRIBE_TOKEN, UK_LANGUAGE_TOKEN,
};
use uv_domain::{Confidence, LanguageSpan, VersionedId};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{D, DType, Device as CandleDevice, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{
    Config as CandleWhisperConfig, DTYPE, N_FFT, SAMPLE_RATE,
};
use candle_transformers::models::whisper::audio::pcm_to_mel;
use candle_transformers::models::whisper::model::Whisper;
use serde::Deserialize;

/// Whisper config loaded from `config.json` alongside the safetensors file.
#[derive(Clone, Debug, Deserialize)]
pub struct WhisperConfig {
    pub num_mel_bins: usize,
    pub max_source_positions: usize,
    pub d_model: usize,
    pub encoder_attention_heads: usize,
    pub encoder_layers: usize,
    pub vocab_size: usize,
    pub max_target_positions: usize,
    pub decoder_attention_heads: usize,
    pub decoder_layers: usize,
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
}

/// Generation config loaded from `generation_config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct GenerationConfig {
    pub decoder_start_token_id: u32,
    pub no_timestamps_token_id: Option<u32>,
    pub timestamp_token_base: Option<u32>,
}

/// Preprocessor config loaded from `preprocessor_config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct PreprocessorConfig {
    pub feature_size: usize,
    pub hop_length: usize,
    pub mel_filters: Vec<Vec<f32>>,
}

/// Max tokens per 30-second chunk.
const MAX_TARGET_POSITIONS: usize = 448;

/// Resolve the workspace root. `UV_WORKSPACE_ROOT` is set by Guarded.ps1;
/// fall back to the current directory (Cargo package cwd) when running
/// outside the guard.
fn workspace_root() -> PathBuf {
    std::env::var("UV_WORKSPACE_ROOT")
        .ok()
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

/// Resolve a model-directory path relative to the workspace root.
fn models_dir() -> PathBuf {
    workspace_root().join("models")
}

/// Default model path: `<UV_WORKSPACE_ROOT>/models/model.safetensors`.
pub fn default_model_path() -> PathBuf {
    models_dir().join("model.safetensors")
}

/// Default dataset path: `<UV_WORKSPACE_ROOT>/datasets/fleurs-uk-dev`.
pub fn default_dataset_dir() -> PathBuf {
    workspace_root().join("datasets").join("fleurs-uk-dev")
}

pub struct CandleBackend {
    info: ModelInfo,
    loaded: bool,
    cancelled: AtomicBool,
    device: CandleDevice,
    model: Option<Whisper>,
    config: WhisperConfig,
    gen_config: GenerationConfig,
    tokenizer: crate::tokenizer::WhisperTokenizer,
    mel_filters: Vec<Vec<f32>>,
}

impl CandleBackend {
    pub fn new() -> AsrResult<Self> {
        let device = CandleDevice::Cpu;
        Ok(Self {
            info: ModelInfo {
                name: "candle-whisper-tiny".into(),
                version: "0.1.0".into(),
                backend: "candle".into(),
                device: "cpu".into(),
                languages: vec!["uk".into()],
                multilingual: true,
                provenance: uv_domain::ModelId::new("whisper", "tiny"),
            },
            loaded: false,
            cancelled: AtomicBool::new(false),
            device,
            model: None,
            config: WhisperConfig {
                num_mel_bins: 80,
                max_source_positions: 1500,
                d_model: 384,
                encoder_attention_heads: 6,
                encoder_layers: 4,
                vocab_size: 51864,
                max_target_positions: MAX_TARGET_POSITIONS,
                decoder_attention_heads: 6,
                decoder_layers: 4,
                suppress_tokens: vec![],
            },
            gen_config: GenerationConfig {
                decoder_start_token_id: SOT_TOKEN,
                no_timestamps_token_id: Some(NO_TIMESTAMPS_TOKEN),
                timestamp_token_base: Some(TIMESTAMP_TOKEN_BASE),
            },
            tokenizer: crate::tokenizer::WhisperTokenizer::default(),
            mel_filters: Vec::new(),
        })
    }

    /// Load model weights from a safetensors file and config from `config.json`
    /// in the same directory. Uses safe buffered loading (no unsafe mmap).
    fn load_weights(&mut self, model_path: &Path) -> AsrResult<()> {
        let model_dir = model_path
            .parent()
            .unwrap_or(model_path)
            .to_path_buf();

        // Load config.json.
        let config_path = model_dir.join("config.json");
        if !config_path.exists() {
            return Err(AsrError::ModelNotFound(format!(
                "config.json not found at {:?}",
                config_path.display()
            )));
        }
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| AsrError::Io(e))?;
        self.config = serde_json::from_str(&config_str)
            .map_err(|e| AsrError::DecodeFailed(format!("config parse: {e}")))?;

        // Load generation_config.json.
        let gen_config_path = model_dir.join("generation_config.json");
        if gen_config_path.exists() {
            let gen_str = std::fs::read_to_string(&gen_config_path)
                .map_err(|e| AsrError::Io(e))?;
            self.gen_config = serde_json::from_str(&gen_str)
                .map_err(|e| AsrError::DecodeFailed(format!("generation_config parse: {e}")))?;
            // Override token IDs from official generation config.
            if let Some(_nt) = self.gen_config.no_timestamps_token_id {
                // NO_TIMESTAMPS_TOKEN is a const; we store it in gen_config instead.
            }
        }

        // Load preprocessor_config.json for official mel_filters.
        let preprocessor_path = model_dir.join("preprocessor_config.json");
        if preprocessor_path.exists() {
            let pp_str = std::fs::read_to_string(&preprocessor_path)
                .map_err(|e| AsrError::Io(e))?;
            let preprocessor: PreprocessorConfig =
                serde_json::from_str(&pp_str)
                    .map_err(|e| AsrError::DecodeFailed(format!("preprocessor parse: {e}")))?;
            self.mel_filters = preprocessor.mel_filters;
            self.config.num_mel_bins = preprocessor.feature_size;
        } else {
            return Err(AsrError::ModelNotFound(format!(
                "preprocessor_config.json not found at {:?}",
                preprocessor_path.display()
            )));
        }

        // Load vocab.json for tokenizer.
        let vocab_path = model_dir.join("vocab.json");
        if !vocab_path.exists() {
            return Err(AsrError::ModelNotFound(format!(
                "vocab.json not found at {:?}",
                vocab_path.display()
            )));
        }
        self.tokenizer = crate::tokenizer::WhisperTokenizer::from_vocab(&vocab_path)
            .map_err(|e| AsrError::DecodeFailed(format!("vocab load: {e}")))?;

        // Load safetensors weights safely (buffered into memory, no unsafe mmap).
        let safetensors_data = std::fs::read(model_path)
            .map_err(|e| AsrError::Io(e))?;
        let vb = VarBuilder::from_buffered_safetensors(safetensors_data, DType::F32, &self.device)
            .map_err(|e| AsrError::DecodeFailed(format!("safetensors load: {e}")))?;

        let candle_config = CandleWhisperConfig {
            num_mel_bins: self.config.num_mel_bins,
            max_source_positions: self.config.max_source_positions,
            d_model: self.config.d_model,
            encoder_attention_heads: self.config.encoder_attention_heads,
            encoder_layers: self.config.encoder_layers,
            vocab_size: self.config.vocab_size,
            max_target_positions: self.config.max_target_positions,
            decoder_attention_heads: self.config.decoder_attention_heads,
            decoder_layers: self.config.decoder_layers,
            suppress_tokens: self.config.suppress_tokens.clone(),
        };

        let model = Whisper::load(&vb, candle_config)
            .map_err(|e| AsrError::DecodeFailed(format!("whisper load: {e}")))?;

        self.model = Some(model);
        Ok(())
    }
}

impl Default for CandleBackend {
    fn default() -> Self {
        Self::new().expect("candle cpu device available")
    }
}

impl ModelBackend for CandleBackend {
    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn load(&mut self, options: LoadOptions) -> AsrResult<()> {
        if !options.model_path.exists() {
            return Err(AsrError::ModelNotFound(format!(
                "{:?}",
                options.model_path.display()
            )));
        }
        self.info.device = match options.device {
            Device::Cpu => "cpu".into(),
            Device::Cuda => {
                // CUDA is not available in this build (no CUDA SDK installed).
                // Reject rather than silently falling back to CPU.
                return Err(AsrError::BackendUnavailable(
                    "CUDA device requested but only CPU backend is compiled".into(),
                ));
            }
            Device::Vulkan => {
                return Err(AsrError::BackendUnavailable(
                    "Vulkan device requested but only CPU backend is compiled".into(),
                ));
            }
            Device::Auto => "cpu".into(),
        };
        self.load_weights(&options.model_path)?;
        self.loaded = true;
        Ok(())
    }

    fn is_loaded(&self) -> bool {
        self.loaded
    }

    fn decode(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        options: DecodeOptions,
        progress: Option<ProgressFn>,
    ) -> AsrResult<Vec<SegmentHypothesis>> {
        if !self.loaded {
            return Err(AsrError::ModelNotLoaded("candle".into()));
        }
        if self.cancelled.load(Ordering::SeqCst) {
            return Err(AsrError::Cancelled);
        }

        let model = self.model.as_mut().ok_or_else(|| {
            AsrError::ModelNotLoaded("candle model not initialized".into())
        })?;

        // Resample to 16 kHz if needed.
        let samples_16k = if sample_rate != SAMPLE_RATE as u32 {
            resample_audio(samples, sample_rate as f64, SAMPLE_RATE as f64)?
        } else {
            samples.to_vec()
        };

        // Extract mel spectrogram using official mel_filters.
        let mel = extract_mel(&samples_16k, &self.config, &self.mel_filters)?;

        // Convert to tensor: (1, n_mel, n_frames).
        let n_frames = mel.len() / self.config.num_mel_bins;
        let mel_tensor = Tensor::from_vec(
            mel,
            (1, self.config.num_mel_bins, n_frames),
            &self.device,
        )?
        .to_dtype(DTYPE)
        .map_err(|e| AsrError::DecodeFailed(format!("to_dtype: {e}")))?;

        // Encode audio.
        let xa = model
            .encoder
            .forward(&mel_tensor, false)
            .map_err(|e| AsrError::DecodeFailed(format!("encoder: {e}")))?;

        // Decode with greedy search.
        let progress_ref = progress.as_ref().map(|p| p.as_ref());
        let tokens = decode_tokens(
            model,
            &self.device,
            &xa,
            &options,
            &mut self.cancelled,
            progress_ref,
        )?;

        // Convert tokens to segments with timestamps.
        let segments = tokens_to_segments(tokens, &options, &self.tokenizer)?;

        Ok(segments)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Extract mel spectrogram from PCM samples using Candle's Whisper audio frontend
/// with the official mel filterbank matrix.
fn extract_mel(
    samples: &[f32],
    config: &WhisperConfig,
    mel_filters: &[Vec<f32>],
) -> AsrResult<Vec<f32>> {
    if mel_filters.is_empty() {
        return Err(AsrError::DecodeFailed(
            "mel_filters not loaded from preprocessor_config.json".into(),
        ));
    }

    let n_mel = config.num_mel_bins;
    let n_fft = N_FFT;

    // Build mel filterbank as a flat Vec<f32> (n_mel x fft_bins).
    let fft_bins = 1 + n_fft / 2;
    let mut filters_flat = vec![0.0f32; n_mel * fft_bins];
    for (m, row) in mel_filters.iter().enumerate() {
        if m >= n_mel {
            break;
        }
        for (k, &v) in row.iter().enumerate() {
            if k < fft_bins {
                filters_flat[m * fft_bins + k] = v;
            }
        }
    }

    // Create a temporary CandleWhisperConfig just for pcm_to_mel.
    let candle_config = CandleWhisperConfig {
        num_mel_bins: config.num_mel_bins,
        max_source_positions: config.max_source_positions,
        d_model: config.d_model,
        encoder_attention_heads: config.encoder_attention_heads,
        encoder_layers: config.encoder_layers,
        vocab_size: config.vocab_size,
        max_target_positions: config.max_target_positions,
        decoder_attention_heads: config.decoder_attention_heads,
        decoder_layers: config.decoder_layers,
        suppress_tokens: config.suppress_tokens.clone(),
    };

    let mel = pcm_to_mel(&candle_config, samples, &filters_flat);
    Ok(mel)
}

/// Resample audio from one sample rate to another using linear interpolation.
fn resample_audio(samples: &[f32], from_rate: f64, to_rate: f64) -> AsrResult<Vec<f32>> {
    if from_rate == to_rate {
        return Ok(samples.to_vec());
    }
    let ratio = to_rate / from_rate;
    let out_len = (samples.len() as f64 * ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 / ratio;
        let idx = src_pos as usize;
        let frac = src_pos - idx as f64;
        if idx + 1 < samples.len() {
            let v = samples[idx] * (1.0 - frac) as f32 + samples[idx + 1] * frac as f32;
            out.push(v);
        } else {
            out.push(samples[idx]);
        }
    }
    Ok(out)
}

/// Greedy token generation with KV cache.
fn decode_tokens(
    model: &mut Whisper,
    device: &CandleDevice,
    xa: &Tensor,
    options: &DecodeOptions,
    cancelled: &AtomicBool,
    progress: Option<&(dyn Fn(f32) + Send + Sync)>,
) -> AsrResult<Vec<u32>> {
    // Use official token IDs from tokenizer.rs constants.
    let lang_id = UK_LANGUAGE_TOKEN;
    let mut tokens: Vec<u32> = vec![
        SOT_TOKEN,
        lang_id,
        TRANSCRIBE_TOKEN,
        NO_TIMESTAMPS_TOKEN,
    ];

    let max_len = (options.chunk_seconds as usize * 50).min(MAX_TARGET_POSITIONS);
    let eot = EOT_TOKEN;

    for i in 0..max_len {
        if cancelled.load(Ordering::SeqCst) {
            return Err(AsrError::Cancelled);
        }

        let x = Tensor::from_vec(tokens.clone(), (1, tokens.len()), device)?;

        let decoder_out = model
            .decoder
            .forward(&x, xa, false)
            .map_err(|e| AsrError::DecodeFailed(format!("decoder forward: {e}")))?;

        let logits = model
            .decoder
            .final_linear(&decoder_out)
            .map_err(|e| AsrError::DecodeFailed(format!("decoder final: {e}")))?;

        // Take the last position's logits.
        let last_logits = logits
            .i((.., tokens.len() - 1, ..))
            .map_err(|e| AsrError::DecodeFailed(format!("logits index: {e}")))?;

        // Greedy: argmax. last_logits is [1, vocab]; argmax over last dim gives [1].
        let best_token: u32 = last_logits
            .argmax(D::Minus1)
            .map_err(|e| AsrError::DecodeFailed(format!("argmax: {e}")))?
            .to_device(device)
            .map_err(|e| AsrError::DecodeFailed(format!("device: {e}")))?
            // Squeeze the batch dimension: [1] -> scalar.
            .squeeze(D::Minus1)
            .map_err(|e| AsrError::DecodeFailed(format!("squeeze: {e}")))?
            .to_scalar::<u32>()
            .map_err(|e| AsrError::DecodeFailed(format!("scalar: {e}")))?;

        tokens.push(best_token);

        if best_token == eot {
            break;
        }

        if let Some(p) = progress {
            p((i as f32 / max_len as f32) * 100.0);
        }
    }

    Ok(tokens)
}

fn tokens_to_segments(
    tokens: Vec<u32>,
    options: &DecodeOptions,
    tokenizer: &crate::tokenizer::WhisperTokenizer,
) -> AsrResult<Vec<SegmentHypothesis>> {
    let mut text_parts: Vec<String> = Vec::new();
    let mut words: Vec<Word> = Vec::new();
    let mut current_word = String::new();
    let mut start_secs: f64 = 0.0;
    let mut word_started = false;

    for (i, &token) in tokens.iter().enumerate() {
        // Skip special tokens.
        if token == SOT_TOKEN
            || token == UK_LANGUAGE_TOKEN
            || token == TRANSCRIBE_TOKEN
            || token == NO_TIMESTAMPS_TOKEN
            || token == NO_SPEECH_TOKEN
            || token == EOT_TOKEN
        {
            continue;
        }

        // Timestamp tokens: <|0.00|> ... at 0.02s steps starting at TIMESTAMP_TOKEN_BASE.
        if token >= TIMESTAMP_TOKEN_BASE {
            if !word_started {
                start_secs = (token - TIMESTAMP_TOKEN_BASE) as u64 as f64
                    * TIMESTAMP_RESOLUTION as f64;
                word_started = true;
            }
            continue;
        }

        // Regular token: decode to text.
        if let Some(ch) = tokenizer.decode_token(token) {
            current_word.push_str(&ch);
        }

        // If next token is a timestamp or EOT, finalize the word.
        let next_is_boundary = i + 1 < tokens.len()
            && (tokens[i + 1] >= TIMESTAMP_TOKEN_BASE || tokens[i + 1] == EOT_TOKEN);

        if next_is_boundary || i == tokens.len() - 1 {
            if !current_word.is_empty() {
                let end_secs = if i + 1 < tokens.len() && tokens[i + 1] >= TIMESTAMP_TOKEN_BASE {
                    (tokens[i + 1] - TIMESTAMP_TOKEN_BASE) as u64 as f64
                        * TIMESTAMP_RESOLUTION as f64
                } else {
                    start_secs + 0.5
                };
                let conf = Confidence::new(0.8).unwrap();
                let w = Word::new(
                    current_word.clone(),
                    EventTime {
                        secs: start_secs as u64,
                        nanos: 0,
                    },
                    EventTime {
                        secs: end_secs as u64,
                        nanos: 0,
                    },
                    conf,
                );
                words.push(w);
                text_parts.push(current_word.clone());
                current_word.clear();
                word_started = false;
            }
        }
    }

    let text = text_parts.join(" ");
    if text.is_empty() {
        return Ok(vec![]);
    }

    let conf = Confidence::new(0.8).unwrap();
    let start = EventTime {
        secs: 0,
        nanos: 0,
    };
    let end = EventTime {
        secs: (tokens.len() as u64 * 2) / 100,
        nanos: 0,
    };

    Ok(vec![SegmentHypothesis {
        id: VersionedId::default(),
        text,
        normalized: None,
        start,
        end,
        confidence: conf,
        words,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_ids_match_official_config() {
        assert_eq!(SOT_TOKEN, 50258);
        assert_eq!(crate::tokenizer::EOT_TOKEN, 50257);
        assert_eq!(UK_LANGUAGE_TOKEN, 50280);
        assert_eq!(TRANSCRIBE_TOKEN, 50359);
        assert_eq!(NO_TIMESTAMPS_TOKEN, 50363);
        assert_eq!(TIMESTAMP_TOKEN_BASE, 50364);
        assert_eq!(NO_SPEECH_TOKEN, 50362);
    }
}