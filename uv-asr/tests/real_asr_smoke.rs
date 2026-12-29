//! Real ASR smoke test: end-to-end pipeline with actual Candle Whisper.
//!
//! Requires the official safetensors model in `models/` and the FLEURS
//! Ukrainian dev clip in `datasets/fleurs-uk-dev/`. Both are downloaded
//! by Guarded.ps1 `model-safetensors` and are pinned with SHA-256.
//!
//! This test FAILS (not skips) if model or audio is absent — no silent
//! PASS without real inference (SPEC requirement).
//!
//! What it verifies:
//!   1. Real model loads from safetensors (no mock).
//!   2. Silence does not fabricate Ukrainian text.
//!   3. Real Ukrainian speech produces a transcript.
//!   4. WER/CER measured against the FLEURS reference (independent,
//!      not hardcoded).
//!   5. Timestamps are monotonic and within audio duration.
//!   6. Real TXT/SRT/JSON export produced.

use std::time::Instant;

use uv_asr::{DecodeOptions, LoadOptions, Recognizer};
use uv_asr::candle_backend::CandleBackend;
use uv_eval::{cer, wer};
use uv_export::{to_srt, to_vtt, SubtitleEntry};

fn workspace_root() -> std::path::PathBuf {
    std::env::var("UV_WORKSPACE_ROOT")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            // When running outside Guarded.ps1, walk up from CARGO_MANIFEST_DIR
            // to find the workspace root.
            let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
            manifest_dir.parent().unwrap_or(manifest_dir).to_path_buf()
        })
}

const MODEL_SAFETENSORS: &str = "models/model.safetensors";
const MODEL_CONFIG: &str = "models/config.json";
const FLEURS_WAV: &str = "datasets/fleurs-uk-dev/2478363477344304799.wav";
const FLEURS_REFERENCE: &str = "datasets/fleurs-uk-dev/smoke-reference.json";

fn model_path() -> std::path::PathBuf { workspace_root().join(MODEL_SAFETENSORS) }
fn config_path() -> std::path::PathBuf { workspace_root().join(MODEL_CONFIG) }
fn fleurs_wav() -> std::path::PathBuf { workspace_root().join(FLEURS_WAV) }
fn fleurs_ref() -> std::path::PathBuf { workspace_root().join(FLEURS_REFERENCE) }

fn require_exists(path: &std::path::Path, what: &str) {
    if !path.exists() {
        panic!(
            "cargo-smoke FAIL: {what} not found at {:?}. \
             Run Guarded.ps1 model-safetensors first, and ensure the FLEURS \
             dev archive is present under datasets/.",
            path.display()
        );
    }
}

fn load_reference() -> String {
    let data = std::fs::read_to_string(&fleurs_ref())
        .unwrap_or_else(|e| panic!("failed to read {:?}: {e}", fleurs_ref().display()));
    let json: serde_json::Value = serde_json::from_str(&data)
        .unwrap_or_else(|e| panic!("failed to parse {:?}: {e}", fleurs_ref().display()));
    json["reference"]
        .as_str()
        .expect("smoke-reference.json has no 'reference' field")
        .to_string()
}

fn export_outputs(hyps: &[uv_asr::SegmentHypothesis], prefix: &std::path::Path) {
    let entries: Vec<SubtitleEntry> = hyps
        .iter()
        .enumerate()
        .map(|(i, h)| SubtitleEntry {
            index: (i + 1) as u64,
            start: h.start.as_seconds_f64(),
            end: h.end.as_seconds_f64(),
            lines: vec![h.text.clone()],
            speaker: None,
        })
        .collect();

    let srt = to_srt(&entries);
    std::fs::write(prefix.with_extension("srt"), &srt).unwrap();

    let vtt = to_vtt(&entries);
    std::fs::write(prefix.with_extension("vtt"), &vtt).unwrap();

    let txt: String = hyps.iter().map(|h| h.text.as_str()).collect::<Vec<_>>().join("\n");
    std::fs::write(prefix.with_extension("txt"), &txt).unwrap();

    let json_export = uv_export::JsonExport {
        schema: uv_export::SCHEMA_VERSION.to_string(),
        job_id: hyps.first().map(|_| "smoke").unwrap_or("none").to_string(),
        model: "whisper-tiny".to_string(),
        language: Some("uk".into()),
        duration_secs: hyps
            .iter()
            .map(|h| h.end.as_seconds_f64())
            .fold(0.0f64, f64::max)
            .into(),
        rtf: None,
        created: uv_export::now_iso(),
        segments: hyps
            .iter()
            .map(|h| uv_export::JsonSegment {
                id: h.id.to_string(),
                text: h.text.clone(),
                normalized: h.normalized.clone(),
                start_secs: h.start.as_seconds_f64(),
                end_secs: h.end.as_seconds_f64(),
                confidence: h.confidence.value(),
                speaker: None,
                uncertain: false,
                unspeakable: h.unspeakable,
                words: h
                    .words
                    .iter()
                    .map(|w| uv_export::JsonWord {
                        id: w.id.to_string(),
                        text: w.text.clone(),
                        start_secs: w.start.as_seconds_f64(),
                        end_secs: w.end.as_seconds_f64(),
                        confidence: w.confidence.value(),
                        alternatives: w.alternatives.iter().map(|a| a.text.clone()).collect(),
                        uncertain: w.uncertain,
                    })
                    .collect(),
            })
            .collect(),
    };
    let json_text = serde_json::to_string_pretty(&json_export).unwrap();
    std::fs::write(prefix.with_extension("json"), &json_text).unwrap();
}

#[test]
fn real_asr_smoke() {
    require_exists(&model_path(), "safetensors model");
    require_exists(&config_path(), "model config.json");
    require_exists(&fleurs_wav(), "FLEURS Ukrainian WAV");
    require_exists(&fleurs_ref(), "FLEURS smoke reference JSON");

    let reference = load_reference();

    // ---- Decode the real Ukrainian audio ----
    let (_decoded_audio, resampled) = uv_audio::decode_to_asr(&fleurs_wav()).unwrap();
    eprintln!(
        "REAL AUDIO: {:.2}s @ {}Hz, {} channels, {} samples",
        resampled.duration_secs,
        resampled.sample_rate,
        1,
        resampled.samples.len()
    );
    assert!(
        (resampled.duration_secs - 9.84).abs() < 0.5,
        "unexpected audio duration: {}s",
        resampled.duration_secs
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
        .decode(
            &resampled.samples,
            16000,
            DecodeOptions::default(),
            None,
        )
        .unwrap();
    let elapsed = start.elapsed();

    let audio_secs = resampled.samples.len() as f64 / 16000.0;
    let rtf = elapsed.as_secs_f64() / audio_secs;

    eprintln!(
        "REAL ASR: {} segments in {:?} → RTF = {:.4}",
        hyps.len(),
        elapsed,
        rtf
    );
    eprintln!("TRANSCRIPT: {:?}", hyps.iter().map(|h| &h.text).collect::<Vec<_>>());

    // ---- Silence test: no fabricated text ----
    let silence: Vec<f32> = vec![0.0; 16000 * 3];
    let silence_hyps = rec
        .decode(&silence, 16000, DecodeOptions::default(), None)
        .unwrap();
    assert!(
        silence_hyps.is_empty()
            || silence_hyps.iter().all(|h| h.text.trim().is_empty()),
        "silence should not produce fabricated Ukrainian text: {:?}",
        silence_hyps
            .iter()
            .map(|h| &h.text)
            .collect::<Vec<_>>()
    );

    // ---- Real speech must produce non-empty transcript ----
    assert!(
        !hyps.is_empty(),
        "real Ukrainian speech produced no segments"
    );
    let transcript: String = hyps.iter().map(|h| h.text.as_str()).collect::<Vec<_>>().join(" ");
    assert!(!transcript.trim().is_empty(), "transcript is empty");

    // ---- WER/CER against FLEURS reference (independent measurement) ----
    let wer_result = wer(&reference, &transcript);
    let cer_result = cer(&reference, &transcript);
    eprintln!(
        "WER: {:.4} (subs={} dels={} ins={} ref_words={} hyp_words={})",
        wer_result.wer(),
        wer_result.substitutions,
        wer_result.deletions,
        wer_result.insertions,
        wer_result.reference_words,
        wer_result.hypothesis_words
    );
    eprintln!(
        "CER: {:.4} (subs={} dels={} ins={} ref_chars={} hyp_chars={})",
        cer_result.cer(),
        cer_result.substitutions,
        cer_result.deletions,
        cer_result.insertions,
        cer_result.reference_chars,
        cer_result.hypothesis_chars
    );

    // Whisper tiny on clean FLEURS should be intelligible; WER < 1.0 is a
    // very loose sanity bound (not a quality gate — just a sanity check).
    assert!(
        wer_result.wer() < 1.0,
        "WER >= 1.0 means transcript is worse than empty: {:?}",
        transcript
    );

    // ---- Timestamps monotonic and within audio duration ----
    let mut prev_end = 0.0f64;
    for h in &hyps {
        let s = h.start.as_seconds_f64();
        let e = h.end.as_seconds_f64();
        assert!(s >= prev_end - 0.01, "timestamps not monotonic: {s} < {prev_end}");
        assert!(e <= audio_secs + 0.5, "segment end {e} beyond audio duration {audio_secs}");
        prev_end = e;
    }

    // ---- Real TXT/SRT/JSON export ----
    let target_dir = workspace_root().join("target");
    std::fs::create_dir_all(&target_dir).unwrap();
    export_outputs(&hyps, &target_dir.join("smoke-real"));

    eprintln!("REAL ASR SMOKE PASS: RTF={rtf:.4}, WER={:.4}, CER={:.4}", wer_result.wer(), cer_result.cer());
}