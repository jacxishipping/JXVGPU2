use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult};

use crate::policy::{SchedulerConfig, SchedulingPolicy};
use crate::task::{
    CancellationToken, QueuedTask, TaskHandle, TaskId, TaskPriority, TaskReceipt, TaskStatus,
};
use crate::work_queue::PriorityWorkQueue;
use crate::work_stealing::WorkStealingRing;
use crate::worker::{spawn_worker_thread, SharedWorkerContext};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutorMetrics {
    pub policy: SchedulingPolicy,
    pub num_workers: usize,
    pub active_workers: usize,
    pub queue_depth: usize,
    pub max_queue_depth: usize,
    pub completed_tasks: u64,
    pub failed_tasks: u64,
    pub cancelled_tasks: u64,
}

/// Multithreaded work-stealing execution engine for a virtual compute device.
pub struct ParallelExecutor {
    shared: Arc<SharedWorkerContext>,
    next_task_id: AtomicU64,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl std::fmt::Debug for ParallelExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParallelExecutor")
            .field("metrics", &self.metrics())
            .finish()
    }
}

impl ParallelExecutor {
    pub fn new(config: SchedulerConfig) -> Self {
        let num_workers = config.num_workers.max(1);
        let priority_queue = Arc::new(PriorityWorkQueue::new(config.max_queue_depth));
        let (steal_ring, local_deques) = WorkStealingRing::new(num_workers);

        let shared = Arc::new(SharedWorkerContext {
            config,
            priority_queue,
            steal_ring,
            queued_tasks: AtomicUsize::new(0),
            work_generation: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            active_workers: AtomicUsize::new(0),
            completed_tasks: AtomicU64::new(0),
            failed_tasks: AtomicU64::new(0),
            cancelled_tasks: AtomicU64::new(0),
        });

        let mut handles = Vec::with_capacity(num_workers);
        for (idx, deque) in local_deques.into_iter().enumerate() {
            handles.push(spawn_worker_thread(idx, deque, Arc::clone(&shared)));
        }

        Self {
            shared,
            next_task_id: AtomicU64::new(1),
            workers: Mutex::new(handles),
        }
    }

    pub fn num_workers(&self) -> usize {
        self.shared.config.num_workers
    }

    /// Submits an asynchronous compute job with priority and optional timeout.
    pub fn submit<F>(
        &self,
        name: impl Into<String>,
        priority: TaskPriority,
        timeout: Option<Duration>,
        job: F,
    ) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        if self.shared.shutdown.load(Ordering::Acquire) {
            return Err(JxError::Device("executor is shutting down".into()));
        }

        let max_depth = self.shared.priority_queue.max_depth();
        // Reserve a unified queue slot atomically across both `steal_ring` and `priority_queue`
        // so `TaskPriority::Normal` cannot bypass backpressure.
        loop {
            let cur = self.shared.queued_tasks.load(Ordering::Acquire);
            if cur >= max_depth {
                return Err(JxError::ResourceLimitExceeded(format!(
                    "scheduler work queue full (depth {cur}/{max_depth}) — backpressure active"
                )));
            }
            if self
                .shared
                .queued_tasks
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }

        let id: TaskId = self.next_task_id.fetch_add(1, Ordering::Relaxed);
        let token = CancellationToken::new();
        let handle = TaskHandle::new(id, token);
        let effective_timeout = timeout.or(self.shared.config.default_timeout);

        let task = QueuedTask {
            id,
            name: name.into(),
            priority,
            enqueued_at: Instant::now(),
            timeout: effective_timeout,
            handle: handle.clone(),
            job: Box::new(job),
        };

        // Normal priority tasks use the lock-free work-stealing injector;
        // High/Low priority tasks use the strict priority queue.
        if priority == TaskPriority::Normal {
            self.shared.steal_ring.push_global(task);
        } else if let Err(e) = self.shared.priority_queue.push(task) {
            self.shared.queued_tasks.fetch_sub(1, Ordering::AcqRel);
            return Err(e);
        }
        // Publish the enqueue to parked workers: bump the generation first (so a worker that is
        // about to park sees it and re-checks instead), then wake exactly one worker.
        self.shared.work_generation.fetch_add(1, Ordering::SeqCst);
        self.shared.priority_queue.notify_one();

        Ok(handle)
    }

    /// Partitions `[0..total_items)` into `chunk_size` ranges and executes `body(start, end)`
    /// in parallel across worker threads, waiting for all chunks to complete.
    pub fn parallel_for<F>(&self, total_items: usize, chunk_size: usize, body: F) -> JxResult<()>
    where
        F: Fn(usize, usize) -> JxResult<()> + Send + Sync + 'static,
    {
        if total_items == 0 {
            return Ok(());
        }
        let step = chunk_size.max(1);
        let num_chunks = total_items.div_ceil(step);

        if num_chunks == 1 || self.num_workers() <= 1 {
            return body(0, total_items);
        }

        /// RAII guard guaranteeing every already-submitted chunk is waited to completion
        /// before `parallel_for` returns (even on partial submit error or panic), preventing UAF
        /// in callers that partition borrowed slices across worker threads.
        struct JoinAllGuard {
            handles: Vec<TaskHandle>,
        }

        impl Drop for JoinAllGuard {
            fn drop(&mut self) {
                for h in &self.handles {
                    h.cancel();
                }
                for h in self.handles.drain(..) {
                    let _ = h.wait();
                }
            }
        }

        let shared_body = Arc::new(body);
        let mut guard = JoinAllGuard {
            handles: Vec::with_capacity(num_chunks),
        };
        let mut first_err: Option<JxError> = None;

        for chunk_idx in 0..num_chunks {
            let start = chunk_idx * step;
            let end = (start + step).min(total_items);
            let f = Arc::clone(&shared_body);
            match self.submit(
                format!("parallel_chunk_{chunk_idx}"),
                TaskPriority::Normal,
                None,
                move |token| {
                    if token.is_cancelled() {
                        return Ok(());
                    }
                    f(start, end)
                },
            ) {
                Ok(h) => guard.handles.push(h),
                Err(e) => {
                    first_err = Some(e);
                    for h in &guard.handles {
                        h.cancel();
                    }
                    break;
                }
            }
        }

        for h in guard.handles.drain(..) {
            if let Err(e) = h.wait() {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }

        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(())
        }
    }

    pub fn create_command_queue(&self, executor: &Arc<Self>) -> CommandQueue {
        CommandQueue {
            executor: Arc::clone(executor),
            in_flight: Mutex::new(Vec::new()),
            accesses: Mutex::new(Vec::new()),
        }
    }

    pub fn metrics(&self) -> ExecutorMetrics {
        ExecutorMetrics {
            policy: self.shared.config.policy,
            num_workers: self.shared.config.num_workers,
            active_workers: self.shared.active_workers.load(Ordering::Relaxed),
            queue_depth: self.shared.queued_tasks.load(Ordering::Acquire),
            max_queue_depth: self.shared.priority_queue.max_depth(),
            completed_tasks: self.shared.completed_tasks.load(Ordering::Relaxed),
            failed_tasks: self.shared.failed_tasks.load(Ordering::Relaxed),
            cancelled_tasks: self.shared.cancelled_tasks.load(Ordering::Relaxed),
        }
    }

    pub fn shutdown(&self) {
        if self
            .shared
            .shutdown
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.shared.priority_queue.notify_all();
            if let Ok(mut guard) = self.workers.lock() {
                for handle in guard.drain(..) {
                    let _ = handle.join();
                }
            }
        }
    }
}

impl Drop for ParallelExecutor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Ordered command queue recording submitted tasks and synchronizing their completion.
///
/// In addition to plain submission, [`CommandQueue::enqueue_with_dependencies`] tracks which
/// buffers each in-flight command reads and writes, so commands with real data hazards are
/// ordered automatically while independent commands still run concurrently.
pub struct CommandQueue {
    executor: Arc<ParallelExecutor>,
    in_flight: Mutex<Vec<TaskHandle>>,
    accesses: Mutex<Vec<(BufferId, AccessRecord)>>,
}

/// Opaque host buffer identity used for command-queue hazard tracking.
pub type BufferId = u64;

struct AccessRecord {
    handle: TaskHandle,
    write: bool,
}

fn access_finished(handle: &TaskHandle) -> bool {
    matches!(
        handle.status(),
        TaskStatus::Completed | TaskStatus::Failed | TaskStatus::Cancelled | TaskStatus::TimedOut
    )
}

impl CommandQueue {
    /// Enqueues a command as an independent task.
    ///
    /// Tasks may execute concurrently or out of submission order, so callers must
    /// [`CommandQueue::synchronize`] between commands that have data dependencies - or use
    /// [`CommandQueue::enqueue_with_dependencies`], which orders them automatically.
    pub fn enqueue<F>(&self, name: impl Into<String>, job: F) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        self.enqueue_with_priority(name, TaskPriority::Normal, None, job)
    }

    /// Enqueues a command after every in-flight command that conflicts with it.
    ///
    /// A conflict is any prior command writing a buffer this command reads or writes, or reading
    /// a buffer this command writes. Independent commands (disjoint buffers) are never delayed.
    pub fn enqueue_with_dependencies<F>(
        &self,
        name: impl Into<String>,
        reads: &[BufferId],
        writes: &[BufferId],
        job: F,
    ) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        let name = name.into();
        loop {
            let mut accesses = self
                .accesses
                .lock()
                .map_err(|_| JxError::Device("command queue hazard lock poisoned".into()))?;
            accesses.retain(|(_, rec)| !access_finished(&rec.handle));

            let conflicts: Vec<TaskHandle> = accesses
                .iter()
                .filter(|(id, rec)| {
                    let involved = reads.contains(id) || writes.contains(id);
                    involved && (rec.write || writes.contains(id))
                })
                .map(|(_, rec)| rec.handle.clone())
                .collect();

            if conflicts.is_empty() {
                // Submit and register while holding the lock so two concurrent enqueues cannot
                // both observe a clean queue and then register conflicting commands.
                let handle = self
                    .executor
                    .submit(name, TaskPriority::Normal, None, job)?;
                for id in reads {
                    accesses.push((
                        *id,
                        AccessRecord {
                            handle: handle.clone(),
                            write: false,
                        },
                    ));
                }
                for id in writes {
                    accesses.push((
                        *id,
                        AccessRecord {
                            handle: handle.clone(),
                            write: true,
                        },
                    ));
                }
                drop(accesses);
                if let Ok(mut guard) = self.in_flight.lock() {
                    guard.push(handle.clone());
                }
                return Ok(handle);
            }

            // Wait without holding the lock so independent submissions proceed.
            drop(accesses);
            for h in conflicts {
                let _ = h.wait();
            }
        }
    }

    pub fn enqueue_with_priority<F>(
        &self,
        name: impl Into<String>,
        priority: TaskPriority,
        timeout: Option<Duration>,
        job: F,
    ) -> JxResult<TaskHandle>
    where
        F: FnOnce(&CancellationToken) -> JxResult<()> + Send + 'static,
    {
        let handle = self.executor.submit(name, priority, timeout, job)?;
        if let Ok(mut guard) = self.in_flight.lock() {
            guard.push(handle.clone());
        }
        Ok(handle)
    }

    /// Waits for all queued commands to finish and returns their execution receipts.
    pub fn synchronize(&self) -> JxResult<Vec<TaskReceipt>> {
        let handles: Vec<TaskHandle> = {
            let mut guard = self
                .in_flight
                .lock()
                .map_err(|_| JxError::Device("command queue lock poisoned".into()))?;
            std::mem::take(&mut *guard)
        };

        let mut receipts = Vec::with_capacity(handles.len());
        for handle in handles {
            receipts.push(handle.wait()?);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        Ok(receipts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn dependent_commands_are_ordered_but_independent_ones_run_concurrently() {
        use std::sync::atomic::AtomicBool;
        use std::sync::mpsc;

        let cfg = SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced);
        let exec = Arc::new(ParallelExecutor::new(cfg));
        let queue = exec.create_command_queue(&exec);

        // Writer on buffer 1 sleeps, then publishes; the reader on buffer 1 must observe it.
        let wrote = Arc::new(AtomicBool::new(false));
        let w = Arc::clone(&wrote);
        queue
            .enqueue_with_dependencies("producer", &[], &[1], move |_| {
                std::thread::sleep(Duration::from_millis(20));
                w.store(true, Ordering::SeqCst);
                Ok(())
            })
            .expect("producer");

        let observed = Arc::new(AtomicBool::new(false));
        let o = Arc::clone(&observed);
        let consumer = queue
            .enqueue_with_dependencies("consumer", &[1], &[], move |_| {
                o.store(wrote.load(Ordering::SeqCst), Ordering::SeqCst);
                Ok(())
            })
            .expect("consumer");
        consumer.wait().expect("consumer done");
        assert!(
            observed.load(Ordering::SeqCst),
            "reader must run only after the writer completed"
        );

        // A blocked writer on buffer 2 must not delay an independent command on buffer 3.
        let release = Arc::new(AtomicBool::new(false));
        let rel = Arc::clone(&release);
        let blocker = queue
            .enqueue_with_dependencies("blocker", &[], &[2], move |_| {
                while !rel.load(Ordering::SeqCst) {
                    std::hint::spin_loop();
                }
                Ok(())
            })
            .expect("blocker");
        let (tx, rx) = mpsc::channel();
        queue
            .enqueue_with_dependencies("independent", &[], &[3], move |_| {
                tx.send(()).expect("send");
                Ok(())
            })
            .expect("independent");
        rx.recv_timeout(Duration::from_secs(2))
            .expect("independent command must run while buffer 2 is busy");
        release.store(true, Ordering::SeqCst);
        blocker.wait().expect("blocker done");
    }

    #[test]
    fn parallel_for_and_command_queue_synchronize() {
        let cfg = SchedulerConfig::for_workers(4, SchedulingPolicy::Balanced);
        let exec = Arc::new(ParallelExecutor::new(cfg));

        let sum = Arc::new(AtomicUsize::new(0));
        let sum_clone = Arc::clone(&sum);

        exec.parallel_for(1000, 128, move |start, end| {
            let local: usize = (start..end).sum();
            sum_clone.fetch_add(local, Ordering::Relaxed);
            Ok(())
        })
        .expect("parallel_for");

        let expected: usize = (0..1000).sum();
        assert_eq!(sum.load(Ordering::Relaxed), expected);

        let queue = exec.create_command_queue(&exec);
        let counter = Arc::new(AtomicUsize::new(0));
        for i in 0..8 {
            let c = Arc::clone(&counter);
            queue
                .enqueue(format!("job-{i}"), move |_| {
                    c.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .expect("enqueue");
        }
        let receipts = queue.synchronize().expect("synchronize");
        assert_eq!(receipts.len(), 8);
        assert_eq!(counter.load(Ordering::Relaxed), 8);
    }

    #[test]
    fn supports_task_cancellation_and_normal_backpressure() {
        let mut cfg = SchedulerConfig::for_workers(1, SchedulingPolicy::Balanced);
        cfg.max_queue_depth = 2;
        let exec = Arc::new(ParallelExecutor::new(cfg));

        let h = exec
            .submit("cancellable", TaskPriority::Low, None, |token| {
                token.cancel();
                Ok(())
            })
            .expect("submit");
        assert!(h.wait().is_err());
        assert_eq!(exec.metrics().cancelled_tasks, 1);

        // Hold the sole worker busy so the next Normal tasks remain queued and trigger real backpressure.
        let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let running = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));

        let g1 = Arc::clone(&gate);
        let r1 = Arc::clone(&running);
        let blocker = exec
            .submit("blocker", TaskPriority::Normal, None, move |_| {
                {
                    let mut started = r1.0.lock().unwrap();
                    *started = true;
                    r1.1.notify_all();
                }
                let mut released = g1.0.lock().unwrap();
                while !*released {
                    released = g1.1.wait(released).unwrap();
                }
                Ok(())
            })
            .expect("blocker");

        {
            let mut started = running.0.lock().unwrap();
            while !*started {
                started = running.1.wait(started).unwrap();
            }
        }

        // Fill queue to max_queue_depth = 2 with Normal tasks.
        let q1 = exec
            .submit("q1", TaskPriority::Normal, None, |_| Ok(()))
            .expect("q1");
        let q2 = exec
            .submit("q2", TaskPriority::Normal, None, |_| Ok(()))
            .expect("q2");
        assert_eq!(exec.metrics().queue_depth, 2);

        // 3rd Normal task MUST fail with backpressure (JXV-H03).
        let overflow = exec.submit("overflow", TaskPriority::Normal, None, |_| Ok(()));
        assert!(matches!(overflow, Err(JxError::ResourceLimitExceeded(_))));

        // Release blocker and verify all queued tasks finish cleanly.
        {
            let mut released = gate.0.lock().unwrap();
            *released = true;
            gate.1.notify_all();
        }
        blocker.wait().expect("blocker done");
        q1.wait().expect("q1 done");
        q2.wait().expect("q2 done");
        assert_eq!(exec.metrics().queue_depth, 0);
    }

    #[test]
    fn stale_generation_skips_parking() {
        // Regression for the 16-thread inference collapse: a worker that snapshotted the work
        // generation before checking the queues must not park (for the full timeout) when work was
        // enqueued in between. With a changed generation the wait returns immediately.
        let queue = PriorityWorkQueue::new(4);
        let generation = AtomicU64::new(0);
        let expected = generation.load(Ordering::SeqCst);
        generation.fetch_add(1, Ordering::SeqCst);

        let start = Instant::now();
        queue.wait_for_work(&generation, expected, Duration::from_millis(200));
        assert!(
            start.elapsed() < Duration::from_millis(50),
            "parked despite pending work: {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn parallel_for_joins_already_submitted_chunks_on_partial_submit_error() {
        // JXV-C02 regression: if submit fails mid-loop due to backpressure, already-running
        // chunks MUST finish before `parallel_for` returns Err (preventing raw-pointer UAF).
        let mut cfg = SchedulerConfig::for_workers(2, SchedulingPolicy::Balanced);
        cfg.max_queue_depth = 2;
        let exec = Arc::new(ParallelExecutor::new(cfg));

        let in_flight = Arc::new(AtomicUsize::new(0));
        let in_flight_clone = Arc::clone(&in_flight);

        let res = exec.parallel_for(20, 1, move |_, _| {
            in_flight_clone.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(15));
            in_flight_clone.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        });

        assert!(
            res.is_err(),
            "expected backpressure error on 20 chunks with depth=2"
        );
        assert_eq!(
            in_flight.load(Ordering::SeqCst),
            0,
            "all launched chunks must complete before parallel_for returns"
        );
    }
}
