# UkrVoice

**Експериментальне відкрите ядро локального розпізнавання українського мовлення на Rust.**

UkrVoice aims to make offline Ukrainian speech recognition practical for journalists, video editors, researchers and people who need to keep recordings on their own devices.

## Статус / Status

Рання розробка (0.1.0-dev), не готовий комерційний реліз. Робочий простір містить Rust CLI, аудіодекодування, прототип Whisper через Candle, нормалізацію українського тексту, формати експорту й тести. Точність, швидкість, таймкоди, діаризація, GPU та довгі записи потребують окремої перевірки. Не використовуйте неперевірені транскрипції для критичних рішень.

This is an experimental source snapshot, not a production product. The existing decoder uses official Whisper Tiny model weights, not a newly trained model. No quality or performance claims are made until independently measured. **Known issue:** the first public FLEURS development smoke produced byte-encoded/garbled Cyrillic; tokenizer decoding and accuracy validation are pending. The experimental backend is not ready for reliable Ukrainian transcription.

## Запуск / Getting started

Install Rust (edition 2024; checked development toolchain 1.101.0) and a compatible native build toolchain. From the repository root (PowerShell):

```powershell
pwsh -NoProfile -File scripts/Get-Model.ps1
cargo build --workspace --locked
cargo run -p ukrvoice-cli --locked -- doctor
cargo run -p ukrvoice-cli --locked -- transcribe --input recording.wav --language uk --output results --format txt,srt,json,vtt
```

The model download is separate and verified against the pinned SHA-256 values. Run from the repository root so the model is found under models/. Input audio files are local and are not included in the repository. The transcription path currently targets CPU; no GPU support is claimed.

## Architecture

| Crate | Role |
| --- | --- |
| uv-domain | Shared domain types and configuration |
| uv-audio | Audio decoding and resampling |
| uv-asr | Experimental recognition backend and tokenizer |
| uv-segment | Audio segmentation |
| uv-uk | Ukrainian text processing |
| uv-eval | Accuracy and evaluation metrics |
| uv-export | Transcript and subtitle formats |
| uv-jobs | Job-management groundwork |
| uv-diarization | Diarization groundwork, not a validated diarizer |
| ukrvoice-cli | Command-line entry point |

## Reproduce the smoke test

See [evaluation instructions](docs/EVALUATION.md). Results must include raw transcript, reference, WER/CER, elapsed time, timestamp validation and exports. A single development clip is not an accuracy benchmark.

## Contribution

Contributions that improve Ukrainian recognition, regional accents, audio processing, reproducibility and accessibility are welcome. Please see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

The project's source code is licensed under Apache-2.0. Third-party model, dataset and dependency licenses remain their own; see [THIRD_PARTY.md](docs/THIRD_PARTY.md).
