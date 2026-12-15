use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use jxvgpu_core::{JxError, JxResult};

use crate::task::{QueuedTask, TaskPriority};

/// Bounded 3-tier priority queue (`High` > `Normal` > `Low`) with backpressure enforcement.
pub struct PriorityWorkQueue {
    max_depth: usize,
    current_depth: AtomicUsize,
    queues: Mutex<[VecDeque<QueuedTask>; 3]>,
    not_empty: Condvar,
}

impl PriorityWorkQueue {
    pub fn new(max_depth: usize) -> Self {
        Self {
            max_depth: max_depth.max(1),
            current_depth: AtomicUsize::new(0),
            queues: Mutex::new([VecDeque::new(), VecDeque::new(), VecDeque::new()]),
            not_empty: Condvar::new(),
        }
    }

    pub(crate) fn push(&self, task: QueuedTask) -> JxResult<()> {
        let mut guards = self
            .queues
            .lock()
            .map_err(|_| JxError::Device("priority queue lock poisoned".into()))?;

        let depth = guards[0].len() + guards[1].len() + guards[2].len();
        if depth >= self.max_depth {
            return Err(JxError::ResourceLimitExceeded(format!(
                "scheduler work queue full (depth {depth}/{}) — backpressure active",
                self.max_depth
            )));
        }

        let idx = match task.priority {
            TaskPriority::High => 2,
            TaskPriority::Normal => 1,
            TaskPriority::Low => 0,
        };
        guards[idx].push_back(task);
        self.current_depth.store(depth + 1, Ordering::Release);
        drop(guards);
        self.not_empty.notify_one();
        Ok(())
    }

    pub(crate) fn try_pop(&self) -> Option<QueuedTask> {
        let mut guards = self.queues.lock().ok()?;
        for idx in [2, 1, 0] {
            if let Some(task) = guards[idx].pop_front() {
                let remaining = guards[0].len() + guards[1].len() + guards[2].len();
                self.current_depth.store(remaining, Ordering::Release);
                return Some(task);
            }
        }
        None
    }

    /// Waits for work only if the work generation is unchanged since `expected`.
    ///
    /// Normal-priority tasks are enqueued on the work-stealing ring, not on this queue, so a
    /// predicate that only inspects the queues can miss them. `generation` is bumped by
    /// [`crate::ParallelExecutor::submit`] for both enqueue paths; taking the mutex around the
    /// predicate check makes the increment-then-notify sequence race-free (no lost wakeup).
    pub(crate) fn wait_for_work(&self, generation: &AtomicU64, expected: u64, timeout: Duration) {
        if let Ok(guards) = self.queues.lock() {
            let empty = guards[0].is_empty() && guards[1].is_empty() && guards[2].is_empty();
            if empty && generation.load(Ordering::SeqCst) == expected {
                let _ = self.not_empty.wait_timeout(guards, timeout);
            }
        }
    }

    /// Wakes exactly one parked worker.
    ///
    /// The mutex is held while notifying so a wakeup cannot slip between a waiter's predicate
    /// check and its wait. One notification per submitted task avoids waking every worker for a
    /// single chunk (thundering herd), which previously saturated the kernel with futex churn.
    pub fn notify_one(&self) {
        if let Ok(_guard) = self.queues.lock() {
            self.not_empty.notify_one();
        }
    }

    /// Wakes every parked worker (used on shutdown).
    pub fn notify_all(&self) {
        if let Ok(_guard) = self.queues.lock() {
            self.not_empty.notify_all();
        }
    }

    pub fn depth(&self) -> usize {
        self.current_depth.load(Ordering::Acquire)
    }

    pub fn max_depth(&self) -> usize {
        self.max_depth
    }
}
