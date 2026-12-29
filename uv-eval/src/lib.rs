//! Evaluation metrics: WER/CER (Levenshtein over Unicode graphemes/words),
//! DER, RTF, confidence calibration. No accuracy derived from internal
//! confidence. See SPEC section 6.

use std::f64;

/// Levenshtein distance over a sequence of comparable items.
fn levenshtein<T: PartialEq + Clone>(a: &[T], b: &[T]) -> usize {
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    // Two rolling rows.
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr: Vec<usize> = vec![0; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

/// Split text into words on Unicode whitespace.
fn words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// Split text into Unicode grapheme clusters (approximated by extended
/// grapheme clusters via unicode-segmentation would be ideal; here we count
/// Unicode scalar values as graphemes per SPEC "без байтового рахунку").
fn graphemes(text: &str) -> Vec<char> {
    text.chars().collect()
}

/// WER result breakdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WerResult {
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub reference_words: usize,
    pub hypothesis_words: usize,
}

impl WerResult {
    pub fn wer(&self) -> f64 {
        let denom = self.reference_words.max(1);
        (self.substitutions + self.deletions + self.insertions) as f64 / denom as f64
    }
}

/// Word error rate with alignment counts.
pub fn wer(reference: &str, hypothesis: &str) -> WerResult {
    let r = words(reference);
    let h = words(hypothesis);
    let (subs, dels, ins) = align(&r, &h);
    WerResult {
        substitutions: subs,
        deletions: dels,
        insertions: ins,
        reference_words: r.len(),
        hypothesis_words: h.len(),
    }
}

/// CER result breakdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CerResult {
    pub substitutions: usize,
    pub deletions: usize,
    pub insertions: usize,
    pub reference_chars: usize,
    pub hypothesis_chars: usize,
}

impl CerResult {
    pub fn cer(&self) -> f64 {
        let denom = self.reference_chars.max(1);
        (self.substitutions + self.deletions + self.insertions) as f64 / denom as f64
    }
}

/// Character error rate over Unicode scalar values.
pub fn cer(reference: &str, hypothesis: &str) -> CerResult {
    let r = graphemes(reference);
    let h = graphemes(hypothesis);
    let (subs, dels, ins) = align(&r, &h);
    CerResult {
        substitutions: subs,
        deletions: dels,
        insertions: ins,
        reference_chars: r.len(),
        hypothesis_chars: h.len(),
    }
}

/// Alignment counts via Levenshtein backtrace (substitution/deletion/insertion).
fn align<T: PartialEq + Clone>(a: &[T], b: &[T]) -> (usize, usize, usize) {
    let m = a.len();
    let n = b.len();
    let mut dp: Vec<Vec<usize>> = vec![vec![0; n + 1]; m + 1];
    for i in 0..=m {
        dp[i][0] = i;
    }
    for j in 0..=n {
        dp[0][j] = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    // Backtrace to count operation types.
    let mut i = m;
    let mut j = n;
    let mut subs = 0usize;
    let mut dels = 0usize;
    let mut ins = 0usize;
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && dp[i][j] == dp[i - 1][j - 1] + if a[i - 1] == b[j - 1] { 0 } else { 1 } {
            if a[i - 1] != b[j - 1] {
                subs += 1;
            }
            i -= 1;
            j -= 1;
        } else if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            dels += 1;
            i -= 1;
        } else {
            ins += 1;
            j -= 1;
        }
    }
    (subs, dels, ins)
}

/// Real-time factor: processing_seconds / audio_duration_seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rtf {
    pub processing_secs: f64,
    pub audio_duration_secs: f64,
}

impl Rtf {
    pub fn value(self) -> Option<f64> {
        if self.audio_duration_secs > 0.0 && self.audio_duration_secs.is_finite() {
            Some(self.processing_secs / self.audio_duration_secs)
        } else {
            None
        }
    }
}

/// Diarization error rate (simplified speaker-attribution variant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DerResult {
    pub speaker_error_seconds: f64,
    pub total_scored_seconds: f64,
    pub missed_seconds: f64,
    pub false_alarm_seconds: f64,
}

impl DerResult {
    pub fn der(self) -> Option<f64> {
        let denom = self.total_scored_seconds;
        if denom > 0.0 && denom.is_finite() {
            Some(
                (self.speaker_error_seconds + self.missed_seconds + self.false_alarm_seconds)
                    / denom,
            )
        } else {
            None
        }
    }
}

/// Expected calibration error (confidence binning).
#[derive(Clone, Debug)]
pub struct EceResult {
    pub ece: f64,
    pub coverage: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wer_exact_match() {
        let r = wer("здрастуйте світ", "здрастуйте світ");
        assert_eq!(r.wer(), 0.0);
        assert_eq!(r.substitutions, 0);
        assert_eq!(r.deletions, 0);
        assert_eq!(r.insertions, 0);
    }

    #[test]
    fn wer_substitution_deletion_insertion() {
        let r = wer("кіт сидить на маті", "кіт сидить маті");
        // "на" deleted
        assert_eq!(r.deletions, 1);
        assert_eq!(r.wer(), 1.0 / 4.0);
    }

    #[test]
    fn wer_empty_reference() {
        let r = wer("", "니네");
        assert_eq!(r.reference_words, 0);
        assert_eq!(r.wer(), r.insertions as f64); // denom max(1)
    }

    #[test]
    fn cer_counts_graphemes_not_bytes() {
        let r = cer("추가", "추가");
        assert_eq!(r.cer(), 0.0);
        let r = cer("й", "і");
        assert_eq!(r.substitutions, 1);
        assert_eq!(r.reference_chars, 1);
    }

    #[test]
    fn rtf_value() {
        let r = Rtf {
            processing_secs: 15.0,
            audio_duration_secs: 60.0,
        };
        assert!((r.value().unwrap() - 0.25).abs() < 1e-9);
        let r = Rtf {
            processing_secs: 1.0,
            audio_duration_secs: 0.0,
        };
        assert!(r.value().is_none());
    }

    #[test]
    fn der_value() {
        let d = DerResult {
            speaker_error_seconds: 2.0,
            total_scored_seconds: 100.0,
            missed_seconds: 1.0,
            false_alarm_seconds: 1.0,
        };
        assert!((d.der().unwrap() - 0.04).abs() < 1e-9);
    }
}
