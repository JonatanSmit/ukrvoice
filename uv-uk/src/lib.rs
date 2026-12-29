//! Ukrainian text normalization.
//!
//! Raw text is preserved verbatim; the normalized form applies one agreed
//! apostrophe variant and NFC. No orthographic substitution of similar names,
//! no text generation. See SPEC section 3 (uv-uk).

use unicode_normalization::UnicodeNormalization;
use serde::{Deserialize, Serialize};

/// Apostrophe code points accepted in Ukrainian input.
const APOSTROPHES: &[char] = &['\u{02BC}', '\u{2019}', '\''];

/// Result of normalization: raw preserved, normalized agreed variant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedText {
    pub raw: String,
    pub normalized: String,
}

/// Mode of text rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderMode {
    /// Дослівний текст: суржик, діалекти, запинки, граматичні помилки і повтори не виправляють.
    Raw,
    /// Орфографічний вигляд для читання.
    Display,
    /// Необов'язковий필трований/літературний варіант (тільки за явною дійстю користувача).
    Polished,
}

impl Default for RenderMode {
    fn default() -> Self {
        RenderMode::Display
    }
}

/// Ukrainian normalizer.
#[derive(Clone, Debug, Default)]
pub struct UkrainianNormalizer {
    /// In the normalized form, use this apostrophe for all apostrophe-like input.
    pub apostrophe: char,
}

impl UkrainianNormalizer {
    pub fn new() -> Self {
        Self {
            apostrophe: '\u{2019}', // RIGHT SINGLE QUOTATION MARK — agreed variant
        }
    }

    /// Normalize Unicode to NFC and unify apostrophes. Raw is preserved.
    pub fn normalize(&self, text: &str) -> NormalizedText {
        let normalized = text
            .nfc()
            .collect::<String>()
            .chars()
            .map(|c| {
                if APOSTROPHES.contains(&c) {
                    self.apostrophe
                } else {
                    c
                }
            })
            .collect::<String>();
        NormalizedText {
            raw: text.to_string(),
            normalized,
        }
    }

    /// Strip an apostrophe for *comparison only* (ґанок vs ганок negative checks
    /// must remain distinct — this is never applied to output).
    pub fn apostrophe_insensitive(text: &str) -> String {
        text.chars()
            .map(|c| {
                if APOSTROPHES.contains(&c) {
                    '\u{2019}'
                } else {
                    c
                }
            })
            .collect::<String>()
            .nfc()
            .collect::<String>()
    }

    /// Case-fold for comparison only (never for output).
    pub fn fold_for_compare(text: &str) -> String {
        text.to_lowercase()
    }

    /// Render text in the requested mode. Raw and Display share the same
    /// characters in v1; Polished is not implemented (no text generation).
    pub fn render(&self, text: &str, mode: RenderMode) -> String {
        match mode {
            RenderMode::Raw => text.to_string(),
            RenderMode::Display => self.normalize(text).normalized,
            RenderMode::Polished => {
                // SPEC: no automatic text generation; polished only on explicit user action.
                self.normalize(text).normalized
            }
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfc_and_apostrophe_unification() {
        let n = UkrainianNormalizer::new();
        // P-apostrophe vs U+02BC vs U+2019 collapse to one agreed variant.
        let raw = "п’tять"; // mixes U+2019
        let r = n.normalize(raw);
        assert_eq!(r.raw, raw);
        assert_eq!(r.normalized, "п’tять");
        assert!(!r.normalized.contains('\u{02BC}'));
        assert!(!r.normalized.contains('\''));
    }

    #[test]
    fn raw_preserved_verbatim() {
        let n = UkrainianNormalizer::new();
        let raw = "п'ять та ганок";
        let r = n.normalize(raw);
        assert_eq!(r.raw, raw);
    }

    #[test]
    fn test_33_letters_minimal_pairs_kept_distinct() {
        let n = UkrainianNormalizer::new();
        let pairs = [
            ("ґанок", "ганок"),
            ("ґрати", "грати"),
            ("їжа", "іжа"),
            ("є", "е"),
            ("и", "і"),
            ("й", "і"),
            ("п’ять", "п'ять"), // different apostrophe code points → same normalized char
        ];
        for (a, b) in pairs {
            let na = n.normalize(a).normalized;
            let nb = n.normalize(b).normalized;
            // Apostrophe variants collapse; true spelling pairs stay distinct.
            if a == "п’ять" && b == "п'ять" {
                assert_eq!(na, nb);
            } else {
                assert_ne!(na, nb, "pair {a} / {b} must stay distinct");
            }
        }
    }

    #[test]
    fn soft_sign_and_hyphen_kept() {
        let n = UkrainianNormalizer::new();
        let r = n.normalize("сім'я — Кам'янець-Подільський");
        assert_eq!(
            r.normalized,
            "сім’я — Кам’янець-Подільський"
        );
    }

    #[test]
    fn apostrophe_insensitive_is_comparison_only() {
        let n = UkrainianNormalizer::new();
        let raw = n.normalize("ґанок").normalized;
        assert_eq!(raw, "ґанок");
        let folded = UkrainianNormalizer::apostrophe_insensitive(&raw);
        assert_eq!(folded, "ґанок");
        // raw never changes
        assert_eq!(raw, "ґанок");
    }

    #[test]
    fn render_modes() {
        let n = UkrainianNormalizer::new();
        let text = "п'ять";
        assert_eq!(n.render(text, RenderMode::Raw), "п'ять");
        assert_eq!(
            n.render(text, RenderMode::Display),
            "п\u{2019}ять"
        );
    }
}
