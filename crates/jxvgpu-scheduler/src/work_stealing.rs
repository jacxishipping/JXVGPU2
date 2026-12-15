use std::sync::Arc;

use crossbeam_deque::{Injector, Steal, Stealer, Worker};

/// Lock-free work-stealing ring combining a shared `Injector` and per-worker deques.
pub struct WorkStealingRing<T> {
    injector: Arc<Injector<T>>,
    stealers: Arc<Vec<Stealer<T>>>,
}

impl<T> Clone for WorkStealingRing<T> {
    fn clone(&self) -> Self {
        Self {
            injector: Arc::clone(&self.injector),
            stealers: Arc::clone(&self.stealers),
        }
    }
}

impl<T> WorkStealingRing<T> {
    pub fn new(num_workers: usize) -> (Self, Vec<Worker<T>>) {
        let injector = Arc::new(Injector::new());
        let mut workers = Vec::with_capacity(num_workers);
        let mut stealers = Vec::with_capacity(num_workers);

        for _ in 0..num_workers {
            let w = Worker::new_fifo();
            stealers.push(w.stealer());
            workers.push(w);
        }

        (
            Self {
                injector,
                stealers: Arc::new(stealers),
            },
            workers,
        )
    }

    pub fn push_global(&self, item: T) {
        self.injector.push(item);
    }

    /// Pops from local worker deque, then steals batch from global injector, then steals from peers.
    pub fn pop_or_steal(&self, local: &Worker<T>, worker_idx: usize) -> Option<T> {
        if let Some(item) = local.pop() {
            return Some(item);
        }

        loop {
            match self.injector.steal_batch_and_pop(local) {
                Steal::Success(item) => return Some(item),
                Steal::Empty => break,
                Steal::Retry => continue,
            }
        }

        let n = self.stealers.len();
        for offset in 1..n {
            let target = (worker_idx + offset) % n;
            loop {
                match self.stealers[target].steal_batch_and_pop(local) {
                    Steal::Success(item) => return Some(item),
                    Steal::Empty => break,
                    Steal::Retry => continue,
                }
            }
        }

        None
    }
}
