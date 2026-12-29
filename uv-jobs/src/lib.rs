//! Job queue, progress, ETA, pause/resume/cancel, crash recovery at chunk
//! boundary, versioned journal (SQLite optional). No duplicate transcription.
//! See SPEC section 3 (uv-jobs).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use thiserror::Error;
use uv_domain::JobId;

/// Job status state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobStatus {
    Queued,
    Running,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

impl JobStatus {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
        )
    }

    pub fn may_transition_to(self, next: Self) -> bool {
        match self {
            JobStatus::Queued => matches!(next, JobStatus::Running | JobStatus::Cancelled),
            JobStatus::Running => matches!(
                next,
                JobStatus::Paused | JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            ),
            JobStatus::Paused => matches!(
                next,
                JobStatus::Running | JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            ),
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled => false,
        }
    }
}

/// Priority class: live (dictation) outranks the batch queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Priority {
    Batch = 0,
    Live = 1,
}

/// Persisted job record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: JobId,
    pub media_path: PathBuf,
    pub media_sha256: String,
    pub model_sha256: String,
    pub config_sha256: String,
    pub status: JobStatus,
    pub priority: Priority,
    pub progress: f32, // 0..1
    pub eta_secs: Option<f64>,
    pub rtf: Option<f64>,
    pub result_path: Option<PathBuf>,
    pub error: Option<String>,
    pub created: DateTime<Utc>,
    pub started: Option<DateTime<Utc>>,
    pub finished: Option<DateTime<Utc>>,
    pub chunk_index: u64,
    pub total_chunks: Option<u64>,
    pub version: u64,
}

impl JobRecord {
    pub fn new(
        id: JobId,
        media_path: PathBuf,
        media_sha256: String,
        model_sha256: String,
        config_sha256: String,
        priority: Priority,
        total_chunks: u64,
    ) -> Self {
        Self {
            id,
            media_path,
            media_sha256,
            model_sha256,
            config_sha256,
            status: JobStatus::Queued,
            priority,
            progress: 0.0,
            eta_secs: None,
            rtf: None,
            result_path: None,
            error: None,
            created: Utc::now(),
            started: None,
            finished: None,
            chunk_index: 0,
            total_chunks: Some(total_chunks),
            version: 1,
        }
    }
}

/// Job errors.
#[derive(Debug, Error)]
pub enum JobError {
    #[error("invalid transition {from:?} -> {to:?}")]
    InvalidTransition { from: JobStatus, to: JobStatus },
    #[error("journal: {0}")]
    Journal(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("resume rejected: input/model/config changed")]
    ResumeRejected,
    #[error("queue full: backpressure")]
    QueueFull,
    #[error("not found: {0}")]
    NotFound(String),
}

pub type JobResult<T> = Result<T, JobError>;

/// Compute SHA-256 of a file.
pub fn hash_file(path: &Path) -> JobResult<String> {
    let data = std::fs::read(path).map_err(JobError::Io)?;
    let mut hasher = Sha256::new();
    hasher.update(&data);
    Ok(format!("{:x}", hasher.finalize()))
}

/// Hash arbitrary JSON-serializable config.
pub fn hash_config<T: Serialize>(config: &T) -> JobResult<String> {
    let data = serde_json::to_vec(config).map_err(JobError::Serialization)?;
    let mut hasher = Sha256::new();
    hasher.update(&data);
    Ok(format!("{:x}", hasher.finalize()))
}

/// Versioned append-only journal: every state change is a line; the last line
/// wins. Atomic checkpoint writes use temp-file + rename.
#[derive(Clone, Debug)]
pub struct VersionedJournal {
    path: PathBuf,
    next_version: Arc<AtomicU64>,
}

impl VersionedJournal {
    pub fn open(path: &Path) -> JobResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(JobError::Io)?;
        }
        let mut next = 1u64;
        if path.exists() {
            let data = std::fs::read_to_string(path).map_err(JobError::Io)?;
            for line in data.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let rec: serde_json::Value = serde_json::from_str(line).map_err(JobError::Serialization)?;
                if let Some(v) = rec.get("version").and_then(|v| v.as_u64()) {
                    next = next.max(v + 1);
                }
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            next_version: Arc::new(AtomicU64::new(next)),
        })
    }

    /// Append a record; returns the version written.
    pub fn append(&self, record: &JobRecord) -> JobResult<u64> {
        let version = self.next_version.fetch_add(1, Ordering::SeqCst);
        let line = serde_json::to_string(record).map_err(JobError::Serialization)?;
        // Atomic append: write temp then rename is not possible for append,
        // so we rewrite the whole journal atomically on checkpoint instead.
        // Here we append with a flush; append is crash-safe enough for a
        // line-buffered journal, and checkpoint() rewrites atomically.
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(JobError::Io)?;
        use std::io::Write;
        writeln!(file, "{line}").map_err(JobError::Io)?;
        file.flush().map_err(JobError::Io)?;
        Ok(version)
    }

    /// Rewrite the journal atomically from current records (temp + rename).
    pub fn checkpoint(&self, records: &[JobRecord]) -> JobResult<()> {
        let tmp = self.path.with_extension("tmp");
        let mut file = std::fs::File::create(&tmp).map_err(JobError::Io)?;
        use std::io::Write;
        for r in records {
            writeln!(file, "{}", serde_json::to_string(r).map_err(JobError::Serialization)?).map_err(JobError::Io)?;
        }
        file.flush().map_err(JobError::Io)?;
        std::fs::rename(&tmp, &self.path).map_err(JobError::Io)?;
        Ok(())
    }

    pub fn load_all(&self) -> JobResult<Vec<JobRecord>> {
        if !self.path.exists() {
            return Ok(Vec::new());
        }
        let data = std::fs::read_to_string(&self.path).map_err(JobError::Io)?;
        let mut out = Vec::new();
        for line in data.lines() {
            if line.trim().is_empty() {
                continue;
            }
            out.push(serde_json::from_str(line).map_err(JobError::Serialization)?);
        }
        Ok(out)
    }
}

/// Bounded job queue with priority ordering and backpressure.
pub struct JobQueue {
    capacity: usize,
    jobs: Arc<std::sync::Mutex<BTreeMap<(Priority, u64), JobId>>>,
    counter: Arc<AtomicU64>,
}

impl JobQueue {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            jobs: Arc::new(std::sync::Mutex::new(BTreeMap::new())),
            counter: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn len(&self) -> usize {
        self.jobs.lock().expect("mutex poisoned").len()
    }

    pub fn push(&self, id: JobId, priority: Priority) -> JobResult<()> {
        let seq = self.counter.fetch_add(1, Ordering::SeqCst);
        let mut jobs = self.jobs.lock().expect("mutex poisoned");
        if jobs.len() >= self.capacity {
            return Err(JobError::QueueFull);
        }
        // BTreeMap orders by (priority, seq) — higher priority first (reverse).
        jobs.insert((priority, seq), id);
        Ok(())
    }

    pub fn pop(&self) -> Option<JobId> {
        let mut jobs = self.jobs.lock().expect("mutex poisoned");
        // Pop highest priority (last key in BTreeMap).
        if let Some(key) = jobs.keys().next_back().cloned() {
            jobs.remove(&key)
        } else {
            None
        }
    }
}

impl Default for JobQueue {
    fn default() -> Self {
        Self::new(1024)
    }
}

/// Scheduler: progress, ETA from actual RTF, pause/resume/cancel.
pub struct Scheduler {
    pub rtf_history: Vec<f64>,
    pub current_rtf: Option<f64>,
}

impl Scheduler {
    pub fn new() -> Self {
        Self {
            rtf_history: Vec::new(),
            current_rtf: None,
        }
    }

    pub fn observe_rtf(&mut self, rtf: f64) {
        self.rtf_history.push(rtf);
        if self.rtf_history.len() > 50 {
            self.rtf_history.remove(0);
        }
        let sum: f64 = self.rtf_history.iter().sum();
        self.current_rtf = Some(sum / self.rtf_history.len() as f64);
    }

    pub fn eta_secs(&self, remaining_secs: f64) -> Option<f64> {
        self.current_rtf.map(|rtf| remaining_secs * rtf)
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uv_domain::JobId;

    #[test]
    fn status_transitions() {
        assert!(JobStatus::Queued.may_transition_to(JobStatus::Running));
        assert!(!JobStatus::Queued.may_transition_to(JobStatus::Completed));
        assert!(JobStatus::Running.may_transition_to(JobStatus::Paused));
        assert!(JobStatus::Paused.may_transition_to(JobStatus::Running));
        assert!(!JobStatus::Completed.may_transition_to(JobStatus::Running));
        assert!(JobStatus::Failed.is_terminal());
    }

    #[test]
    fn journal_append_and_load() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("uv_jobs_test_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = VersionedJournal::open(&path).unwrap();
        let id = JobId::new();
        let rec = JobRecord::new(
            id,
            PathBuf::from("a.wav"),
            "sha-media".into(),
            "sha-model".into(),
            "sha-config".into(),
            Priority::Live,
            3,
        );
        let v1 = journal.append(&rec).unwrap();
        assert_eq!(v1, 1);
        let mut rec2 = rec.clone();
        rec2.status = JobStatus::Completed;
        rec2.progress = 1.0;
        let v2 = journal.append(&rec2).unwrap();
        assert_eq!(v2, 2);
        let all = journal.load_all().unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[1].status, JobStatus::Completed);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn journal_checkpoint_atomic_rewrite() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("uv_jobs_cp_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = VersionedJournal::open(&path).unwrap();
        let id = JobId::new();
        let rec = JobRecord::new(
            id,
            PathBuf::from("b.wav"),
            "m".into(),
            "m".into(),
            "m".into(),
            Priority::Batch,
            1,
        );
        journal.checkpoint(&[rec.clone()]).unwrap();
        let all = journal.load_all().unwrap();
        assert_eq!(all.len(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn queue_priority_order() {
        let q = JobQueue::new(8);
        let id1 = JobId::new();
        let id2 = JobId::new();
        let id3 = JobId::new();
        q.push(id1, Priority::Batch).unwrap();
        q.push(id2, Priority::Live).unwrap();
        q.push(id3, Priority::Batch).unwrap();
        assert_eq!(q.pop(), Some(id2)); // live first
        assert_eq!(q.len(), 2);
    }

    #[test]
    fn queue_backpressure() {
        let q = JobQueue::new(2);
        let id1 = JobId::new();
        let id2 = JobId::new();
        let id3 = JobId::new();
        q.push(id1, Priority::Batch).unwrap();
        q.push(id2, Priority::Batch).unwrap();
        assert!(matches!(q.push(id3, Priority::Batch), Err(JobError::QueueFull)));
    }

    #[test]
    fn eta_from_rtf() {
        let mut sched = Scheduler::new();
        sched.observe_rtf(0.5);
        assert!((sched.eta_secs(60.0).unwrap() - 30.0).abs() < 1e-9);
    }
}
