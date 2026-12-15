use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::{ServerConfig, ServerConnection, StreamOwned};

use jxvgpu_core::{JxError, JxResult};
use jxvgpu_dist_protocol::{
    AllowlistedTask, ClusterStatusSnapshot, TaskOutput, WireMessage, WorkerCapabilities,
    WorkerNodeStatus, PROTOCOL_VERSION,
};
use jxvgpu_dist_transport::{accept_mtls, read_message, verify_worker_identity, write_message};

#[derive(Debug, Clone)]
pub struct CoordinatorConfig {
    /// Loopback (`127.0.0.1:0` or `127.0.0.1:9443`) by default for secure defaults.
    pub bind_addr: String,
    pub heartbeat_interval_ms: u64,
    pub worker_timeout_ms: u64,
    /// Optional explicit allowlist of authorized worker Ed25519 public keys (hex).
    pub allowed_worker_pubkeys_hex: Option<Vec<String>>,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:9443".to_string(),
            heartbeat_interval_ms: 250,
            worker_timeout_ms: 2_000,
            allowed_worker_pubkeys_hex: None,
        }
    }
}

struct RegisteredWorker {
    capabilities: WorkerCapabilities,
    peer_addr: String,
    stream: StreamOwned<ServerConnection, TcpStream>,
    last_heartbeat: Instant,
    healthy: bool,
    active_tasks: usize,
    completed_tasks: u64,
    failed_tasks: u64,
}

#[derive(Default)]
struct ClusterState {
    workers: BTreeMap<String, Arc<Mutex<RegisteredWorker>>>,
    audit_log: Vec<String>,
}

/// Master Cluster Coordinator managing mTLS-authenticated CPU workers, coarse-grained partitioning,
/// and automatic task reassignment on worker failure or disconnection.
pub struct ClusterCoordinator {
    bind_addr: String,
    state: Arc<Mutex<ClusterState>>,
    stop_flag: Arc<AtomicBool>,
    next_job_id: AtomicU64,
    jobs_completed: Arc<AtomicU64>,
    tasks_reassigned: Arc<AtomicU64>,
    accept_thread: Option<JoinHandle<()>>,
    reaper_thread: Option<JoinHandle<()>>,
}

impl ClusterCoordinator {
    pub fn start(cfg: CoordinatorConfig, server_tls: Arc<ServerConfig>) -> JxResult<Self> {
        let listener = TcpListener::bind(&cfg.bind_addr)?;
        let bound_addr = listener.local_addr()?.to_string();
        listener.set_nonblocking(true)?;

        let state = Arc::new(Mutex::new(ClusterState::default()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let jobs_completed = Arc::new(AtomicU64::new(0));
        let tasks_reassigned = Arc::new(AtomicU64::new(0));

        let state_bg = Arc::clone(&state);
        let stop_bg = Arc::clone(&stop_flag);
        let bound_clone = bound_addr.clone();
        let allowed_keys = Arc::new(cfg.allowed_worker_pubkeys_hex.clone());
        let hb_ms = cfg.heartbeat_interval_ms;
        let worker_timeout_ms = cfg.worker_timeout_ms;
        let active_connections = Arc::new(AtomicUsize::new(0));
        const MAX_CONCURRENT_CONNECTIONS: usize = 64;
        let conn_jobs_shared = Arc::clone(&jobs_completed);
        let conn_reassigned_shared = Arc::clone(&tasks_reassigned);

        let accept_thread = thread::Builder::new()
            .name("jxvgpu-coordinator-accept".to_string())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((tcp, peer)) => {
                            // Handshake + registration run on a per-connection thread so a slow
                            // or hostile client cannot stall the accept loop; the cap bounds
                            // how many handshakes can be in flight at once.
                            if active_connections.fetch_add(1, Ordering::AcqRel)
                                >= MAX_CONCURRENT_CONNECTIONS
                            {
                                active_connections.fetch_sub(1, Ordering::AcqRel);
                                drop(tcp);
                                continue;
                            }
                            let conn_state = Arc::clone(&state_bg);
                            let conn_tls = Arc::clone(&server_tls);
                            let conn_keys = Arc::clone(&allowed_keys);
                            let conn_active = Arc::clone(&active_connections);
                            let conn_bound = bound_clone.clone();
                            let conn_jobs = Arc::clone(&conn_jobs_shared);
                            let conn_reassigned = Arc::clone(&conn_reassigned_shared);
                            let conn_ctx = ConnectionContext {
                                server_tls: conn_tls,
                                state: conn_state,
                                allowed_keys: conn_keys,
                                meters: ClusterMeters {
                                    jobs_completed: conn_jobs,
                                    tasks_reassigned: conn_reassigned,
                                },
                                bound_addr: conn_bound,
                                heartbeat_interval_ms: hb_ms,
                            };
                            let spawned = thread::Builder::new()
                                .name("jxvgpu-coordinator-conn".to_string())
                                .spawn(move || {
                                    handle_connection(tcp, peer, conn_ctx);
                                    conn_active.fetch_sub(1, Ordering::AcqRel);
                                });
                            if spawned.is_err() {
                                active_connections.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(15));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .map_err(|e| {
                JxError::Device(format!("failed to start coordinator accept thread: {e}"))
            })?;

        // Heartbeat reaper: enforces `worker_timeout_ms`, which was previously configured
        // but never checked. Idle workers are probed (draining queued heartbeats) before
        // being declared dead; busy workers are considered alive by definition.
        let stop_reaper = Arc::clone(&stop_flag);
        let state_reaper = Arc::clone(&state);
        let reaper_thread = thread::Builder::new()
            .name("jxvgpu-coordinator-reaper".to_string())
            .spawn(move || {
                let timeout = Duration::from_millis(worker_timeout_ms.max(50));
                let tick = (timeout / 4).max(Duration::from_millis(25));
                while !stop_reaper.load(Ordering::Acquire) {
                    reap_stalled_workers(&state_reaper, timeout);
                    thread::sleep(tick);
                }
            })
            .map_err(|e| JxError::Device(format!("failed to start coordinator reaper: {e}")))?;

        Ok(Self {
            bind_addr: bound_addr,
            state,
            stop_flag,
            next_job_id: AtomicU64::new(1),
            jobs_completed,
            tasks_reassigned,
            accept_thread: Some(accept_thread),
            reaper_thread: Some(reaper_thread),
        })
    }

    pub fn bind_addr(&self) -> &str {
        &self.bind_addr
    }

    pub fn status(&self) -> ClusterStatusSnapshot {
        build_status_snapshot(
            &self.bind_addr,
            &self.state,
            self.jobs_completed.load(Ordering::Relaxed),
            self.tasks_reassigned.load(Ordering::Relaxed),
        )
    }

    pub fn audit_log(&self) -> Vec<String> {
        self.state
            .lock()
            .map(|s| s.audit_log.clone())
            .unwrap_or_default()
    }

    /// Waits until at least `min_workers` healthy authenticated workers are registered, or times out.
    pub fn wait_for_workers(&self, min_workers: usize, timeout: Duration) -> JxResult<()> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.status().healthy_workers >= min_workers {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(20));
        }
        Err(JxError::Device(format!(
            "timed out waiting for {min_workers} workers (currently {})",
            self.status().healthy_workers
        )))
    }

    /// Partitions a dense FP32 matrix multiplication `C[m, n] = A[m, k] * B[k, n]` across all
    /// healthy remote workers by row blocks, collecting results and **automatically retrying**
    /// any failed or disconnected worker's slice on surviving healthy workers.
    pub fn distributed_matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> JxResult<Vec<f32>> {
        if a.len() != m * k || b.len() != k * n {
            return Err(JxError::InvalidArgument(
                "distributed_matmul_f32 dimension mismatch".into(),
            ));
        }

        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(m).max(1);
        let rows_per_part = m.div_ceil(num_partitions);

        let mut partitions: Vec<(usize, usize, AllowlistedTask)> = Vec::new();
        for p in 0..num_partitions {
            let row_start = p * rows_per_part;
            if row_start >= m {
                break;
            }
            let row_end = (row_start + rows_per_part).min(m);
            let m_slice = row_end - row_start;
            let a_rows = a[row_start * k..row_end * k].to_vec();
            partitions.push((
                row_start,
                row_end,
                AllowlistedTask::MatMulRowBlockF32 {
                    m_slice,
                    k,
                    n,
                    a_rows,
                    b: b.to_vec(),
                },
            ));
        }

        let mut c_out = vec![0.0f32; m * n];
        let mut handles = Vec::with_capacity(partitions.len());

        for (task_idx, (row_start, row_end, task)) in partitions.into_iter().enumerate() {
            let task_id = (task_idx + 1) as u64;
            let state_ref = Arc::clone(&self.state);
            let preferred_idx = task_idx;

            // Dispatch partitions concurrently across workers; retry on failover if a worker drops!
            let state_for_thread = Arc::clone(&state_ref);
            handles.push(thread::spawn(move || {
                let (output, retries) =
                    execute_with_failover(&state_for_thread, job_id, task_id, preferred_idx, task)?;
                Ok::<(usize, usize, TaskOutput, u64), JxError>((
                    row_start, row_end, output, retries,
                ))
            }));
        }

        for h in handles {
            let (row_start, row_end, output, retries) = h
                .join()
                .map_err(|_| JxError::Device("distributed dispatch thread panicked".into()))??;
            if retries > 0 {
                self.tasks_reassigned.fetch_add(retries, Ordering::Relaxed);
            }
            match output {
                TaskOutput::VectorF32(rows) => {
                    let expected = (row_end - row_start) * n;
                    if rows.len() != expected {
                        return Err(JxError::Device(
                            "worker returned malformed matmul row block length".into(),
                        ));
                    }
                    c_out[row_start * n..row_end * n].copy_from_slice(&rows);
                }
                _ => {
                    return Err(JxError::Device(
                        "unexpected output variant from worker".into(),
                    ));
                }
            }
        }

        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(c_out)
    }

    /// Partitions an elementwise FP32 vector operation across healthy workers with failover.
    fn distributed_vector_binary(
        &self,
        a: &[f32],
        b: &[f32],
        multiply: bool,
    ) -> JxResult<Vec<f32>> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "distributed vector op length mismatch".into(),
            ));
        }
        if a.is_empty() {
            return Ok(Vec::new());
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(a.len()).max(1);
        let chunk = a.len().div_ceil(num_partitions);

        let mut out = vec![0.0f32; a.len()];
        let mut handles = Vec::new();
        for (task_idx, start) in (0..a.len()).step_by(chunk).enumerate() {
            let end = (start + chunk).min(a.len());
            let task = if multiply {
                AllowlistedTask::VectorMulF32 {
                    a: a[start..end].to_vec(),
                    b: b[start..end].to_vec(),
                }
            } else {
                AllowlistedTask::VectorAddF32 {
                    a: a[start..end].to_vec(),
                    b: b[start..end].to_vec(),
                }
            };
            let state_ref = Arc::clone(&self.state);
            handles.push(thread::spawn(move || {
                let (output, retries) = execute_with_failover(
                    &state_ref,
                    job_id,
                    (task_idx + 1) as u64,
                    task_idx,
                    task,
                )?;
                Ok::<(usize, usize, TaskOutput, u64), JxError>((start, end, output, retries))
            }));
        }

        for h in handles {
            let (start, end, output, retries) = h.join().map_err(|_| {
                JxError::Device("distributed vector dispatch thread panicked".into())
            })??;
            if retries > 0 {
                self.tasks_reassigned.fetch_add(retries, Ordering::Relaxed);
            }
            match output {
                TaskOutput::VectorF32(values) if values.len() == end - start => {
                    out[start..end].copy_from_slice(&values);
                }
                _ => {
                    return Err(JxError::Device(
                        "worker returned malformed vector output".into(),
                    ));
                }
            }
        }

        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// Distributes `out = a + b` across healthy workers with automatic failover.
    pub fn distributed_vec_add_f32(&self, a: &[f32], b: &[f32]) -> JxResult<Vec<f32>> {
        self.distributed_vector_binary(a, b, false)
    }

    /// Distributes `out = a * b` across healthy workers with automatic failover.
    pub fn distributed_vec_mul_f32(&self, a: &[f32], b: &[f32]) -> JxResult<Vec<f32>> {
        self.distributed_vector_binary(a, b, true)
    }

    /// Distributes a dot product across healthy workers, summing partial results.
    pub fn distributed_dot_f32(&self, a: &[f32], b: &[f32]) -> JxResult<f32> {
        if a.len() != b.len() {
            return Err(JxError::InvalidArgument(
                "distributed dot length mismatch".into(),
            ));
        }
        if a.is_empty() {
            return Ok(0.0);
        }
        let job_id = self.next_job_id.fetch_add(1, Ordering::Relaxed);
        let worker_pool = self.healthy_workers()?;
        let num_partitions = worker_pool.len().min(a.len()).max(1);
        let chunk = a.len().div_ceil(num_partitions);

        let mut total = 0.0f32;
        let mut handles = Vec::new();
        for (task_idx, start) in (0..a.len()).step_by(chunk).enumerate() {
            let end = (start + chunk).min(a.len());
            let task = AllowlistedTask::DotProductF32 {
                a: a[start..end].to_vec(),
                b: b[start..end].to_vec(),
            };
            let state_ref = Arc::clone(&self.state);
            handles.push(thread::spawn(move || {
                let (output, retries) = execute_with_failover(
                    &state_ref,
                    job_id,
                    (task_idx + 1) as u64,
                    task_idx,
                    task,
                )?;
                Ok::<(TaskOutput, u64), JxError>((output, retries))
            }));
        }

        for h in handles {
            let (output, retries) = h.join().map_err(|_| {
                JxError::Device("distributed dot dispatch thread panicked".into())
            })??;
            if retries > 0 {
                self.tasks_reassigned.fetch_add(retries, Ordering::Relaxed);
            }
            match output {
                TaskOutput::ScalarF32(value) => total += value,
                _ => {
                    return Err(JxError::Device(
                        "worker returned malformed dot output".into(),
                    ));
                }
            }
        }

        self.jobs_completed.fetch_add(1, Ordering::Relaxed);
        Ok(total)
    }

    fn healthy_workers(&self) -> JxResult<Vec<Arc<Mutex<RegisteredWorker>>>> {
        let st = self
            .state
            .lock()
            .map_err(|_| JxError::Device("cluster state lock poisoned".into()))?;
        let active: Vec<_> = st
            .workers
            .values()
            .filter(|w| w.lock().map(|g| g.healthy).unwrap_or(false))
            .cloned()
            .collect();
        if active.is_empty() {
            return Err(JxError::Device(
                "no healthy authenticated workers connected to coordinator".into(),
            ));
        }
        Ok(active)
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.reaper_thread.take() {
            let _ = h.join();
        }
    }
}

/// Shared, live counters exposed through cluster status responses.
struct ClusterMeters {
    jobs_completed: Arc<AtomicU64>,
    tasks_reassigned: Arc<AtomicU64>,
}

/// Everything a per-connection handler needs, bundled to keep its signature small.
struct ConnectionContext {
    server_tls: Arc<ServerConfig>,
    state: Arc<Mutex<ClusterState>>,
    allowed_keys: Arc<Option<Vec<String>>>,
    meters: ClusterMeters,
    bound_addr: String,
    heartbeat_interval_ms: u64,
}

/// Handles one inbound connection off the accept thread: mTLS handshake, first message,
/// worker registration or cluster-status reply. Never blocks the accept loop.
fn handle_connection(tcp: TcpStream, peer: SocketAddr, ctx: ConnectionContext) {
    let ConnectionContext {
        server_tls,
        state,
        allowed_keys,
        meters,
        bound_addr,
        heartbeat_interval_ms: hb_ms,
    } = ctx;
    let _ = tcp.set_nonblocking(false);
    let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
    let mut tls = match accept_mtls(tcp, server_tls) {
        Ok(t) => t,
        Err(_) => return,
    };
    let first_msg = match read_message(&mut tls) {
        Ok(m) => m,
        Err(_) => return,
    };

    match first_msg {
        WireMessage::RegisterWorker {
            protocol_version,
            identity,
            capabilities,
        } => {
            let auth_res = if protocol_version != PROTOCOL_VERSION {
                Err(JxError::InvalidArgument(format!(
                    "protocol version mismatch: got {protocol_version}, expected {PROTOCOL_VERSION}"
                )))
            } else if identity.worker_id != capabilities.worker_id {
                Err(JxError::InvalidArgument(
                    "signed identity worker_id does not match capabilities.worker_id".into(),
                ))
            } else {
                verify_worker_identity(&identity, allowed_keys.as_deref())
            };

            match auth_res {
                Ok(()) => {
                    let ack = WireMessage::RegisterAck {
                        accepted: true,
                        reason: "authenticated via mTLS + Ed25519".into(),
                        heartbeat_interval_ms: hb_ms,
                    };
                    if write_message(&mut tls, &ack).is_ok() {
                        let wid = capabilities.worker_id.clone();
                        let reg = RegisteredWorker {
                            capabilities,
                            peer_addr: peer.to_string(),
                            stream: tls,
                            last_heartbeat: Instant::now(),
                            healthy: true,
                            active_tasks: 0,
                            completed_tasks: 0,
                            failed_tasks: 0,
                        };
                        if let Ok(mut st) = state.lock() {
                            st.audit_log
                                .push(format!("ADMIT worker={wid} peer={peer} auth=mTLS+Ed25519"));
                            st.workers.insert(wid, Arc::new(Mutex::new(reg)));
                        }
                    }
                }
                Err(err) => {
                    let _ = write_message(
                        &mut tls,
                        &WireMessage::RegisterAck {
                            accepted: false,
                            reason: err.to_string(),
                            heartbeat_interval_ms: 0,
                        },
                    );
                    if let Ok(mut st) = state.lock() {
                        st.audit_log.push(format!(
                            "REJECT worker={} peer={peer} reason={err}",
                            identity.worker_id
                        ));
                    }
                }
            }
        }
        WireMessage::ClusterStatusRequest => {
            let snap = build_status_snapshot(
                &bound_addr,
                &state,
                meters.jobs_completed.load(Ordering::Relaxed),
                meters.tasks_reassigned.load(Ordering::Relaxed),
            );
            let _ = write_message(&mut tls, &WireMessage::ClusterStatusResponse(snap));
        }
        _ => {}
    }
}

/// Marks workers whose heartbeat is older than `timeout` as unhealthy and removes them.
/// Idle workers are first probed: queued heartbeat messages are drained from the socket so
/// a healthy but idle worker is not reaped just because nobody was reading its stream.
fn reap_stalled_workers(state: &Arc<Mutex<ClusterState>>, timeout: Duration) {
    let candidates: Vec<(String, Arc<Mutex<RegisteredWorker>>)> = match state.lock() {
        Ok(st) => st
            .workers
            .iter()
            .filter_map(|(id, worker)| {
                let guard = worker.try_lock().ok()?;
                (guard.active_tasks == 0 && guard.last_heartbeat.elapsed() > timeout)
                    .then(|| (id.clone(), Arc::clone(worker)))
            })
            .collect(),
        Err(_) => return,
    };

    for (worker_id, worker_arc) in candidates {
        let mut dead = false;
        if let Ok(mut worker) = worker_arc.try_lock() {
            let _ = worker
                .stream
                .sock
                .set_read_timeout(Some(Duration::from_millis(20)));
            loop {
                match read_message(&mut worker.stream) {
                    Ok(WireMessage::Heartbeat(ping)) => {
                        worker.last_heartbeat = Instant::now();
                        worker.completed_tasks = worker.completed_tasks.max(ping.completed_tasks);
                        worker.failed_tasks = worker.failed_tasks.max(ping.failed_tasks);
                    }
                    Ok(_) => {}
                    Err(JxError::Io(ref e))
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        break;
                    }
                    Err(_) => {
                        dead = true;
                        break;
                    }
                }
            }
            let _ = worker
                .stream
                .sock
                .set_read_timeout(Some(Duration::from_secs(5)));
            if worker.last_heartbeat.elapsed() > timeout {
                worker.healthy = false;
                dead = true;
            }
        }
        if dead {
            if let Ok(mut st) = state.lock() {
                st.workers.remove(&worker_id);
                st.audit_log
                    .push(format!("REAP worker={worker_id} reason=heartbeat timeout"));
            }
        }
    }
}

impl Drop for ClusterCoordinator {
    fn drop(&mut self) {
        self.stop();
    }
}

fn execute_with_failover(
    state: &Arc<Mutex<ClusterState>>,
    job_id: u64,
    task_id: u64,
    preferred_idx: usize,
    task: AllowlistedTask,
) -> JxResult<(TaskOutput, u64)> {
    let mut attempts = 0u64;
    let max_attempts = 4u64;

    while attempts < max_attempts {
        let candidates: Vec<(String, Arc<Mutex<RegisteredWorker>>)> = {
            let st = state
                .lock()
                .map_err(|_| JxError::Device("cluster state lock poisoned".into()))?;
            st.workers
                .iter()
                .filter(|(_, w)| w.lock().map(|g| g.healthy).unwrap_or(false))
                .map(|(id, w)| (id.clone(), Arc::clone(w)))
                .collect()
        };

        if candidates.is_empty() {
            return Err(JxError::Device(format!(
                "job {job_id} task {task_id} failed: zero healthy workers remaining for failover"
            )));
        }

        let pick = (preferred_idx + attempts as usize) % candidates.len();
        let (worker_id, worker_arc) = &candidates[pick];

        let exec_outcome = {
            let mut w = worker_arc
                .lock()
                .map_err(|_| JxError::Device("worker lock poisoned".into()))?;
            if !w.healthy {
                Err(JxError::Device("worker marked unhealthy".into()))
            } else {
                w.active_tasks += 1;
                let send_res = write_message(
                    &mut w.stream,
                    &WireMessage::ExecuteTask {
                        job_id,
                        task_id,
                        task: task.clone(),
                    },
                );
                let result = match send_res {
                    Ok(()) => read_until_task_reply(&mut w, job_id, task_id),
                    Err(e) => Err(e),
                };
                w.active_tasks = w.active_tasks.saturating_sub(1);

                match result {
                    Ok(out) => {
                        w.completed_tasks += 1;
                        w.last_heartbeat = Instant::now();
                        Ok(out)
                    }
                    Err(e) => {
                        w.failed_tasks += 1;
                        w.healthy = false;
                        Err(e)
                    }
                }
            }
        };

        match exec_outcome {
            Ok(out) => return Ok((out, attempts)),
            Err(err) => {
                if let Ok(mut st) = state.lock() {
                    st.audit_log.push(format!(
                        "FAILOVER job={job_id} task={task_id} dropped_worker={worker_id} reason={err}"
                    ));
                }
                // Best-effort cooperative cancel so an abandoned task does not keep running.
                if let Ok(mut w) = worker_arc.try_lock() {
                    let _ =
                        write_message(&mut w.stream, &WireMessage::CancelTask { job_id, task_id });
                }
                attempts += 1;
            }
        }
    }

    Err(JxError::Device(format!(
        "job {job_id} task {task_id} exhausted retry budget ({max_attempts} attempts)"
    )))
}

fn read_until_task_reply(
    worker: &mut RegisteredWorker,
    job_id: u64,
    task_id: u64,
) -> JxResult<TaskOutput> {
    loop {
        match read_message(&mut worker.stream)? {
            WireMessage::Heartbeat(ping) => {
                worker.last_heartbeat = Instant::now();
                worker.completed_tasks = worker.completed_tasks.max(ping.completed_tasks);
                worker.failed_tasks = worker.failed_tasks.max(ping.failed_tasks);
            }
            WireMessage::TaskResult {
                job_id: rj,
                task_id: rt,
                output,
                ..
            } if rj == job_id && rt == task_id => {
                return Ok(output);
            }
            WireMessage::TaskError {
                job_id: rj,
                task_id: rt,
                error,
                ..
            } if rj == job_id && rt == task_id => {
                return Err(JxError::Device(format!("remote worker error: {error}")));
            }
            other => {
                return Err(JxError::Device(format!(
                    "unexpected wire message while awaiting task result: {other:?}"
                )));
            }
        }
    }
}

fn build_status_snapshot(
    bind_addr: &str,
    state: &Arc<Mutex<ClusterState>>,
    jobs_completed: u64,
    tasks_reassigned: u64,
) -> ClusterStatusSnapshot {
    let mut workers = Vec::new();
    let mut healthy_workers = 0usize;
    let mut total_logical_cores = 0usize;
    let mut total_memory_budget_bytes = 0u64;

    if let Ok(st) = state.lock() {
        for w_arc in st.workers.values() {
            if let Ok(w) = w_arc.lock() {
                if w.healthy {
                    healthy_workers += 1;
                    total_logical_cores += w.capabilities.logical_cores;
                    total_memory_budget_bytes = total_memory_budget_bytes
                        .saturating_add(w.capabilities.advertised_memory_budget_bytes);
                }
                workers.push(WorkerNodeStatus {
                    worker_id: w.capabilities.worker_id.clone(),
                    peer_addr: w.peer_addr.clone(),
                    architecture: w.capabilities.architecture.clone(),
                    cpu_model: w.capabilities.cpu_model.clone(),
                    logical_cores: w.capabilities.logical_cores,
                    best_simd: w.capabilities.best_simd,
                    memory_budget_bytes: w.capabilities.advertised_memory_budget_bytes,
                    healthy: w.healthy,
                    active_tasks: w.active_tasks,
                    completed_tasks: w.completed_tasks,
                    failed_tasks: w.failed_tasks,
                    last_heartbeat_age_ms: w.last_heartbeat.elapsed().as_millis() as u64,
                });
            }
        }
    }

    ClusterStatusSnapshot {
        coordinator_bind: bind_addr.to_string(),
        mtls_enforced: true,
        total_workers: workers.len(),
        healthy_workers,
        total_logical_cores,
        total_memory_budget_bytes,
        jobs_completed,
        tasks_reassigned_on_failure: tasks_reassigned,
        workers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jxvgpu_dist_transport::{
        build_mtls_client_config, build_mtls_server_config, ClusterPki, WorkerIdentityKey,
    };
    use jxvgpu_dist_worker::{spawn_worker_node, WorkerNodeConfig};

    #[test]
    fn multi_worker_distributed_matmul_and_disconnect_failover_recovery() {
        let pki = ClusterPki::generate_cluster_ca("jxvgpu-test").expect("CA");
        let server_creds = pki
            .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
            .expect("server cert");
        let worker_a_creds = pki
            .issue_node_cert("worker-a", &["localhost"], false)
            .expect("worker a cert");
        let worker_b_creds = pki
            .issue_node_cert("worker-b", &["localhost"], false)
            .expect("worker b cert");

        let key_a = WorkerIdentityKey::generate("worker-a");
        let key_b = WorkerIdentityKey::generate("worker-b");

        let coord_cfg = CoordinatorConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            heartbeat_interval_ms: 150,
            worker_timeout_ms: 2_000,
            allowed_worker_pubkeys_hex: Some(vec![key_a.public_key_hex(), key_b.public_key_hex()]),
        };

        let mut coordinator = ClusterCoordinator::start(
            coord_cfg,
            build_mtls_server_config(&server_creds).expect("server tls"),
        )
        .expect("start coordinator");

        let mut worker_a = spawn_worker_node(WorkerNodeConfig {
            worker_id: "worker-a".into(),
            coordinator_addr: coordinator.bind_addr().to_string(),
            server_dns_name: "localhost".into(),
            max_threads: 2,
            memory_budget_bytes: 128 * 1024 * 1024,
            identity: key_a,
            tls_client_config: build_mtls_client_config(&worker_a_creds).expect("client a tls"),
        })
        .expect("spawn worker a");

        let mut worker_b = spawn_worker_node(WorkerNodeConfig {
            worker_id: "worker-b".into(),
            coordinator_addr: coordinator.bind_addr().to_string(),
            server_dns_name: "localhost".into(),
            max_threads: 2,
            memory_budget_bytes: 128 * 1024 * 1024,
            identity: key_b,
            tls_client_config: build_mtls_client_config(&worker_b_creds).expect("client b tls"),
        })
        .expect("spawn worker b");

        coordinator
            .wait_for_workers(2, Duration::from_secs(5))
            .expect("2 workers registered");

        let status = coordinator.status();
        assert!(status.mtls_enforced);
        assert_eq!(status.healthy_workers, 2);

        // 1. Distributed MatMul across both independent mTLS worker nodes
        let (m, k, n) = (32, 24, 16);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();

        let mut ref_c = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    ref_c[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }

        let dist_c = coordinator
            .distributed_matmul_f32(&a, &b, m, k, n)
            .expect("distributed matmul across 2 workers");
        for i in 0..(m * n) {
            assert!((dist_c[i] - ref_c[i]).abs() < 1e-3);
        }

        // 1b. Every allowlisted job type is dispatchable end-to-end.
        let va: Vec<f32> = (0..64).map(|i| i as f32 * 0.5).collect();
        let vb: Vec<f32> = (0..64).map(|i| 1.0 + (i % 7) as f32).collect();
        let summed = coordinator
            .distributed_vec_add_f32(&va, &vb)
            .expect("distributed vec add");
        let multiplied = coordinator
            .distributed_vec_mul_f32(&va, &vb)
            .expect("distributed vec mul");
        for i in 0..va.len() {
            assert!((summed[i] - (va[i] + vb[i])).abs() < 1e-5);
            assert!((multiplied[i] - va[i] * vb[i]).abs() < 1e-4);
        }
        let dot = coordinator
            .distributed_dot_f32(&va, &vb)
            .expect("distributed dot");
        let dot_ref: f32 = va.iter().zip(vb.iter()).map(|(x, y)| x * y).sum();
        assert!((dot - dot_ref).abs() < 1e-3);

        // 2. Kill worker-a abruptly and verify the coordinator safely detects the disconnect,
        // reassigns its partition to surviving worker-b, and produces exact results!
        worker_a.stop();
        thread::sleep(Duration::from_millis(50));

        let failover_c = coordinator
            .distributed_matmul_f32(&a, &b, m, k, n)
            .expect("distributed matmul must succeed after worker-a disconnect failover");
        for i in 0..(m * n) {
            assert!((failover_c[i] - ref_c[i]).abs() < 1e-3);
        }

        let post = coordinator.status();
        assert_eq!(post.healthy_workers, 1);
        assert!(post.tasks_reassigned_on_failure >= 1);
        assert_eq!(post.jobs_completed, 5);

        worker_b.stop();
        coordinator.stop();
    }

    #[test]
    fn stalled_worker_is_reaped_within_timeout() {
        let pki = ClusterPki::generate_cluster_ca("jxvgpu-reap-test").expect("CA");
        let server_creds = pki
            .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
            .expect("server cert");
        let worker_creds = pki
            .issue_node_cert("worker-r", &["localhost"], false)
            .expect("worker cert");
        let key = WorkerIdentityKey::generate("worker-r");
        let timeout_ms = 500u64;

        let mut coordinator = ClusterCoordinator::start(
            CoordinatorConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                heartbeat_interval_ms: 100,
                worker_timeout_ms: timeout_ms,
                allowed_worker_pubkeys_hex: Some(vec![key.public_key_hex()]),
            },
            build_mtls_server_config(&server_creds).expect("server tls"),
        )
        .expect("start coordinator");

        let mut worker = spawn_worker_node(WorkerNodeConfig {
            worker_id: "worker-r".into(),
            coordinator_addr: coordinator.bind_addr().to_string(),
            server_dns_name: "localhost".into(),
            max_threads: 1,
            memory_budget_bytes: 64 * 1024 * 1024,
            identity: key,
            tls_client_config: build_mtls_client_config(&worker_creds).expect("client tls"),
        })
        .expect("spawn worker");
        coordinator
            .wait_for_workers(1, Duration::from_secs(5))
            .expect("worker registered");
        assert_eq!(coordinator.status().healthy_workers, 1);

        // Stopping the worker stops its heartbeats; the reaper must notice.
        worker.stop();

        let deadline = Instant::now() + Duration::from_millis(timeout_ms * 6 + 2_000);
        while Instant::now() < deadline && coordinator.status().healthy_workers > 0 {
            thread::sleep(Duration::from_millis(50));
        }
        let status = coordinator.status();
        assert_eq!(status.healthy_workers, 0, "stalled worker must be reaped");
        assert!(status.workers.iter().all(|w| !w.healthy));
        assert!(
            coordinator
                .audit_log()
                .iter()
                .any(|line| line.contains("REAP")),
            "reaping must be audited"
        );

        coordinator.stop();
    }
}
