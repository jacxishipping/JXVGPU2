use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_deque::Worker;

use crate::affinity::pin_current_thread_to_core;
use crate::policy::SchedulerConfig;
use crate::task::{QueuedTask, TaskReceipt, TaskStatus};
use crate::work_queue::PriorityWorkQueue;
use crate::work_stealing::WorkStealingRing;

pub(crate) struct SharedWorkerContext {
    pub config: SchedulerConfig,
    pub priority_queue: Arc<PriorityWorkQueue>,
    pub steal_ring: WorkStealingRing<QueuedTask>,
    pub queued_tasks: AtomicUsize,
    /// Monotonic counter bumped on every enqueue (both the priority queue and the steal ring).
    /// Parked workers compare it to the value they saw before sleeping, so a wakeup cannot be lost.
    pub work_generation: AtomicU64,
    pub shutdown: AtomicBool,
    pub active_workers: AtomicUsize,
    pub completed_tasks: AtomicU64,
    pub failed_tasks: AtomicU64,
    pub cancelled_tasks: AtomicU64,
}

pub(crate) fn spawn_worker_thread(
    worker_index: usize,
    local_deque: Worker<QueuedTask>,
    ctx: Arc<SharedWorkerContext>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name(format!("jxvgpu-worker-{worker_index}"))
        .spawn(move || {
            if ctx.config.enable_core_affinity {
                let _ = pin_current_thread_to_core(worker_index);
            }

            let spin_limit = ctx.config.spin_iters();
            let mut idle_spins = 0u32;

            while !ctx.shutdown.load(Ordering::Acquire) {
                // Snapshot before checking the queues: if anything is enqueued afterwards, the
                // generation changes and `wait_for_work` will not park (no lost wakeup).
                let generation = ctx.work_generation.load(Ordering::SeqCst);
                let next_task = ctx
                    .priority_queue
                    .try_pop()
                    .or_else(|| ctx.steal_ring.pop_or_steal(&local_deque, worker_index));

                if let Some(task) = next_task {
                    ctx.queued_tasks.fetch_sub(1, Ordering::AcqRel);
                    idle_spins = 0;
                    execute_task(worker_index, task, &ctx);
                } else if idle_spins < spin_limit {
                    idle_spins += 1;
                    std::hint::spin_loop();
                } else {
                    ctx.priority_queue.wait_for_work(
                        &ctx.work_generation,
                        generation,
                        Duration::from_millis(2),
                    );
                }
            }

            // Drain remaining queued tasks on shutdown so callers waiting on handles never hang.
            while let Some(task) = ctx
                .priority_queue
                .try_pop()
                .or_else(|| ctx.steal_ring.pop_or_steal(&local_deque, worker_index))
            {
                ctx.queued_tasks.fetch_sub(1, Ordering::AcqRel);
                execute_task(worker_index, task, &ctx);
            }
        })
        .expect("failed to spawn jxvgpu worker thread")
}

fn execute_task(worker_index: usize, task: QueuedTask, ctx: &SharedWorkerContext) {
    let queue_wait_us = task.enqueued_at.elapsed().as_micros() as u64;

    if task.handle.cancellation_token().is_cancelled() {
        ctx.cancelled_tasks.fetch_add(1, Ordering::Relaxed);
        task.handle.complete(TaskReceipt {
            id: task.id,
            name: task.name,
            priority: task.priority,
            status: TaskStatus::Cancelled,
            queue_wait_us,
            execution_us: 0,
            worker_index,
            error: Some("cancelled before execution".to_string()),
        });
        return;
    }

    if let Some(limit) = task.timeout {
        if task.enqueued_at.elapsed() > limit {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            task.handle.complete(TaskReceipt {
                id: task.id,
                name: task.name,
                priority: task.priority,
                status: TaskStatus::TimedOut,
                queue_wait_us,
                execution_us: 0,
                worker_index,
                error: Some("timed out while waiting in queue".to_string()),
            });
            return;
        }
    }

    ctx.active_workers.fetch_add(1, Ordering::Relaxed);
    task.handle.mark_running();
    let started = Instant::now();
    let token = task.handle.cancellation_token().clone();

    let outcome = catch_unwind(AssertUnwindSafe(|| (task.job)(&token)));
    let execution_us = started.elapsed().as_micros() as u64;
    ctx.active_workers.fetch_sub(1, Ordering::Relaxed);

    let timed_out = task.timeout.is_some_and(|limit| started.elapsed() > limit);

    let (status, error) = match outcome {
        Ok(Ok(())) if token.is_cancelled() => {
            ctx.cancelled_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::Cancelled,
                Some("cancelled during execution".to_string()),
            )
        }
        Ok(Ok(())) if timed_out => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::TimedOut,
                Some("exceeded execution timeout".to_string()),
            )
        }
        Ok(Ok(())) => {
            ctx.completed_tasks.fetch_add(1, Ordering::Relaxed);
            (TaskStatus::Completed, None)
        }
        Ok(Err(e)) => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (TaskStatus::Failed, Some(e.to_string()))
        }
        Err(_) => {
            ctx.failed_tasks.fetch_add(1, Ordering::Relaxed);
            (
                TaskStatus::Failed,
                Some("task panicked during execution".to_string()),
            )
        }
    };

    task.handle.complete(TaskReceipt {
        id: task.id,
        name: task.name,
        priority: task.priority,
        status,
        queue_wait_us,
        execution_us,
        worker_index,
        error,
    });
}
