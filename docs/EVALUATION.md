# Reproducible evaluation (development snapshot)

The smoke test requires Whisper Tiny and a public FLEURS Ukrainian development sample. It is not a held-out quality measure.

1. Run `pwsh -NoProfile -File scripts/Get-Model.ps1` from the repository root.
2. Download the pinned upstream archive in `fleurs-dev.tar.gz.provenance.json` and verify byte count and SHA-256. Extract only the regular file `dev/2478363477344304799.wav`, after validating its member path, to `datasets/fleurs-uk-dev/2478363477344304799.wav`. Verify its SHA-256 against `fleurs-smoke-reference.json`. Copy the reference JSON to `datasets/fleurs-uk-dev/smoke-reference.json`.
3. In PowerShell at the repository root set `$env:UV_WORKSPACE_ROOT=(Get-Location).Path`, run `cargo test --workspace --locked --test real_asr_smoke -- --nocapture`, and separately run `cargo test --workspace --locked --test frozen_benchmark -- --nocapture`.
4. Check the exported TXT, SRT, VTT and JSON, timestamp ordering, actual reference alignment, and silence behavior. Report WER/CER and RTF separately.

No missing-fixture skip counts as real inference. A single smoke result does not establish release quality. Future tests must use a separate held-out dataset, real long audio, difficult accents/noise, names and numbers.
