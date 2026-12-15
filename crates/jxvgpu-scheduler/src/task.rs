use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

pub type TaskId = u64;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskPriority {
    Low = 0,
    Normal = 1,
    High = 2,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TaskStatus {
    Queued,
    Running,
    Completed,
    Cancelled,
    TimedOut,
    Failed,
}

/// Cooperative cancellation token shared between caller and executing task.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskReceipt {
    pub id: TaskId,
    pub name: String,
    pub priority: TaskPriority,
    pub status: TaskStatus,
    pub queue_wait_us: u64,
    pub execution_us: u64,
    pub worker_index: usize,
    pub error: Option<String>,
}

pub(crate) struct TaskState {
    pub status: TaskStatus,
    pub receipt: Option<TaskReceipt>,
}

/// Handle returned when a task is submitted to a `CommandQueue` or `ParallelExecutor`.
#[derive(Clone)]
pub struct TaskHandle {
    id: TaskId,
    cancel_token: CancellationToken,
    state: Arc<(Mutex<TaskState>, Condvar)>,
}

impl TaskHandle {
    pub(crate) fn new(id: TaskId, cancel_token: CancellationToken) -> Self {
        Self {
            id,
            cancel_token,
            state: Arc::new((
                Mutex::new(TaskState {
                    status: TaskStatus::Queued,
                    receipt: None,
                }),
                Condvar::new(),
            )),
        }
    }

    pub fn id(&self) -> TaskId {
        self.id
    }

    pub fn cancel(&self) {
        self.cancel_token.cancel();
    }

    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.cancel_token
    }

    pub fn status(&self) -> TaskStatus {
        self.state
            .0
            .lock()
            .map(|g| g.status)
            .unwrap_or(TaskStatus::Failed)
    }

    /// Blocks until the task finishes and returns its execution `TaskReceipt`.
    pub fn wait(&self) -> JxResult<TaskReceipt> {
        let (lock, cvar) = &*self.state;
        let mut guard = lock
            .lock()
            .map_err(|_| JxError::Device("task state lock poisoned".into()))?;
        while guard.receipt.is_none() {
            guard = cvar
                .wait(guard)
                .map_err(|_| JxError::Device("task wait condvar poisoned".into()))?;
        }
        let receipt = guard.receipt.clone().expect("receipt present");
        match receipt.status {
            TaskStatus::Completed => Ok(receipt),
            TaskStatus::Cancelled => Err(JxError::Device(format!(
                "task {} ('{}') was cancelled",
                receipt.id, receipt.name
            ))),
            TaskStatus::TimedOut => Err(JxError::Device(format!(
                "task {} ('{}') exceeded execution timeout",
                receipt.id, receipt.name
            ))),
            _ => Err(JxError::Device(
                receipt
                    .error
                    .clone()
                    .unwrap_or_else(|| format!("task {} failed", receipt.id)),
            )),
        }
    }

    pub(crate) fn mark_running(&self) {
        if let Ok(mut guard) = self.state.0.lock() {
            if guard.status == TaskStatus::Queued {
                guard.status = TaskStatus::Running;
            }
        }
    }

    pub(crate) fn complete(&self, receipt: TaskReceipt) {
        let (lock, cvar) = &*self.state;
        if let Ok(mut guard) = lock.lock() {
            guard.status = receipt.status;
            guard.receipt = Some(receipt);
            cvar.notify_all();
        }
    }
}

pub(crate) type BoxedJob = Box<dyn FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static>;

pub(crate) struct QueuedTask {
    pub id: TaskId,
    pub name: String,
    pub priority: TaskPriority,
    pub enqueued_at: Instant,
    pub timeout: Option<Duration>,
    pub handle: TaskHandle,
    pub job: BoxedJob,
}
