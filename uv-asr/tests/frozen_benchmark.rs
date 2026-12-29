//! Frozen benchmark: measures real-time factor (RTF) for CPU decode.
//!
//! Requires the official safetensors model in `models/`. FAILS (not skips)
//! if the model is absent — no silent PASS without real inference.

use std::time::Instant;

use uv_asr::{DecodeOptions, LoadOptions, Recognizer};
use uv_asr::candle_backend::CandleBackend;

fn workspace_root() -> std::path::PathBuf {
    std::env::var("UV_WORKSPACE_ROOT")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
            manifest_dir.parent().unwrap_or(manifest_dir).to_path_buf()
        })
}

const MODEL_SAFETENSORS: &str = "models/model.safetensors";
const MODEL_CONFIG: &str = "models/config.json";
const FLEURS_WAV: &str = "datasets/fleurs-uk-dev/2478363477344304799.wav";

fn model_path() -> std::path::PathBuf { workspace_root().join(MODEL_SAFETENSORS) }
fn config_path() -> std::path::PathBuf { workspace_root().join(MODEL_CONFIG) }
fn fleurs_wav() -> std::path::PathBuf { workspace_root().join(FLEURS_WAV) }

fn require_exists(path: &std::path::Path, what: &str) {
    if !path.exists() {
        panic!(
            "cargo-bench FAIL: {what} not found at {:?}. \
             Run Guarded.ps1 model-safetensors first.",
            path.display()
        );
    }
}

#[test]
fn frozen_benchmark_rtf() {
    require_exists(&model_path(), "safetensors model");
    require_exists(&config_path(), "model config.json");
    require_exists(&fleurs_wav(), "FLEURS Ukrainian WAV");

    // Decode real Ukrainian audio.
    let (_decoded_audio, resampled) = uv_audio::decode_to_asr(&fleurs_wav()).unwrap();
    eprintln!(
        "BENCH AUDIO: {:.2}s @ {}Hz, {} channels",
        resampled.duration_secs, resampled.sample_rate, 1
    );

    let mut rec = Recognizer::new(Box::new(CandleBackend::new().unwrap()));
    rec.load(LoadOptions {
        model_path: model_path(),
        device: uv_asr::Device::Cpu,
        num_threads: Some(4),
        compute: "fp32".into(),
        language: Some("uk".into()),
    })
    .unwrap();

    let start = Instant::now();
    let hyps = rec
        .decode(&resampled.samples, 16000, DecodeOptions::default(), None)
        .unwrap();
    let elapsed = start.elapsed();

    let audio_secs = resampled.samples.len() as f64 / 16000.0;
    let rtf = elapsed.as_secs_f64() / audio_secs;

    eprintln!(
        "BENCHMARK: decode {:.2}s audio in {:?} → RTF = {:.4} ({} segments)",
        audio_secs, elapsed, rtf, hyps.len()
    );

    assert!(rtf.is_finite(), "RTF is not finite");
    assert!(
        !hyps.is_empty(),
        "benchmark decode produced no segments from real audio"
    );

    // RTF is reported for information only (CPU debug mode is slow).
    // It is not a quality gate per SPEC: "do not label silence-only RTF as quality".
    eprintln!("BENCHMARK RTF (info only, not a quality gate): {rtf:.4}");
}