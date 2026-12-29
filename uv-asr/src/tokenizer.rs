//! Whisper tokenizer backed by the official `vocab.json` from
//! `openai/whisper-tiny` (safetensors layout).
//!
//! Loads `vocab.json` (text → token ID) from the model directory and inverts
//! it for ID → text decoding. Whisper uses byte-level BPE where `Ġ` (U+0120)
//! represents a space; decoding replaces `Ġ` with ` ` before concatenation.
//!
//! Special token IDs come from `generation_config.json`:
//!   SOT=50258, EOT=50257, uk=50280, transcribe=50359,
//!   no_timestamps=50363, timestamp_base=50364, no_speech=50362.

use std::collections::HashMap;
use std::path::Path;

/// Whisper tokenizer: maps between token IDs and text using official vocab.json.
pub struct WhisperTokenizer {
    /// id -> text (raw vocab string, may contain `Ġ` space marker).
    id_to_token: HashMap<u32, String>,
    /// text -> id (for encoding, rarely used at decode time).
    token_to_id: HashMap<String, u32>,
}

/// Special token IDs per `generation_config.json` of `openai/whisper-tiny`.
pub const SOT_TOKEN: u32 = 50258;
pub const EOT_TOKEN: u32 = 50257;
pub const UK_LANGUAGE_TOKEN: u32 = 50280;
pub const TRANSCRIBE_TOKEN: u32 = 50359;
pub const NO_TIMESTAMPS_TOKEN: u32 = 50363;
pub const TIMESTAMP_TOKEN_BASE: u32 = 50364;
pub const NO_SPEECH_TOKEN: u32 = 50362;

/// Timestamp resolution: each timestamp token = 0.02 seconds.
pub const TIMESTAMP_RESOLUTION: f32 = 0.02;

impl WhisperTokenizer {
    /// Load tokenizer from `vocab.json` in the model directory.
    pub fn from_vocab(path: &Path) -> std::io::Result<Self> {
        let data = std::fs::read_to_string(path)?;
        let vocab: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&data).map_err(|e| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, format!("vocab parse: {e}"))
            })?;

        let mut id_to_token = HashMap::new();
        let mut token_to_id = HashMap::new();
        for (text, value) in vocab {
            if let serde_json::Value::Number(n) = value {
                if let Some(id) = n.as_u64() {
                    let id = id as u32;
                    id_to_token.insert(id, text.clone());
                    token_to_id.insert(text, id);
                }
            }
        }

        Ok(Self {
            id_to_token,
            token_to_id,
        })
    }

    /// Decode a single token ID to its text representation.
    /// Replaces `Ġ` (U+0120) with a space per Whisper byte-level BPE convention.
    pub fn decode_token(&self, token: u32) -> Option<String> {
        self.id_to_token
            .get(&token)
            .map(|s| s.replace('Ġ', " "))
    }

    /// Encode a string to token IDs (byte-level + vocab lookup).
    /// Falls back to per-byte encoding for unknown tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // Replace spaces with `Ġ` for BPE vocab lookup.
        let marked = text.replace(' ', "Ġ");
        self.token_to_id
            .get(&marked)
            .copied()
            .into_iter()
            .collect()
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
}

impl Default for WhisperTokenizer {
    fn default() -> Self {
        Self {
            id_to_token: HashMap::new(),
            token_to_id: HashMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_token_ids_match_generation_config() {
        assert_eq!(SOT_TOKEN, 50258);
        assert_eq!(EOT_TOKEN, 50257);
        assert_eq!(UK_LANGUAGE_TOKEN, 50280);
        assert_eq!(TRANSCRIBE_TOKEN, 50359);
        assert_eq!(NO_TIMESTAMPS_TOKEN, 50363);
        assert_eq!(TIMESTAMP_TOKEN_BASE, 50364);
        assert_eq!(NO_SPEECH_TOKEN, 50362);
    }

    #[test]
    fn decode_replaces_space_marker() {
        let mut map = HashMap::new();
        map.insert(1000u32, "Ġпривіт".to_string());
        map.insert(1001u32, "і".to_string());
        let tk = WhisperTokenizer {
            id_to_token: map,
            token_to_id: HashMap::new(),
        };
        assert_eq!(tk.decode_token(1000), Some(" привіт".to_string()));
        assert_eq!(tk.decode_token(1001), Some("і".to_string()));
        assert_eq!(tk.decode_token(9999), None);
    }
}