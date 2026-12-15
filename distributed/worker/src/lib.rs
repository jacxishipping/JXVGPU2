use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rustls::ClientConfig;

use jxvgpu_core::{detect_cpu_capabilities, JxError, JxResult, RuntimeConfig};
use jxvgpu_dist_protocol::{
    AllowlistedTask, TaskOutput, WireMessage, WorkerCapabilities, WorkerTelemetryPing,
    PROTOCOL_VERSION,
};
use jxvgpu_dist_transport::{connect_mtls, read_message, write_message, WorkerIdentityKey};
use jxvgpu_kernels::KernelEngine;
use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy};

#[derive(Clone)]
pub struct WorkerNodeConfig {
    pub worker_id: String,
    pub coordinator_addr: String,
    pub server_dns_name: String,
    pub max_threads: usize,
    pub memory_budget_bytes: u64,
    pub identity: WorkerIdentityKey,
    pub tls_client_config: Arc<ClientConfig>,
}

/// Running handle to a remote CPU worker connected to a JX-VGPU Coordinator over mTLS.
pub struct RunningWorker {
    pub worker_id: String,
    stop_flag: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl RunningWorker {
    /// Cleanly disconnects the worker (also usable to simulate abrupt node disconnection in failover tests).
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RunningWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Starts a sandboxed remote worker daemon that authenticates via mTLS + Ed25519 identity,
/// advertises hardware capabilities, sends periodic heartbeats, and executes ONLY allowlisted kernels.
pub fn spawn_worker_node(cfg: WorkerNodeConfig) -> JxResult<RunningWorker> {
    let host = detect_cpu_capabilities()?;
    let rt_cfg = RuntimeConfig::default();
    let effective_threads = cfg.max_threads.min(host.logical_cores).max(1);
    let safe_budget = cfg
        .memory_budget_bytes
        .min(rt_cfg.effective_global_memory_budget_bytes(&host));

    let hostname = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "jxvgpu-node".to_string());

    let capabilities = WorkerCapabilities {
        worker_id: cfg.worker_id.clone(),
        hostname,
        architecture: host.architecture.clone(),
        os: host.os.clone(),
        cpu_model: host.model_name.clone(),
        physical_cores: host.physical_cores,
        logical_cores: host.logical_cores,
        best_simd: host.simd.best_tier(),
        advertised_memory_budget_bytes: safe_budget,
        max_worker_threads: effective_threads,
        is_physical_gpu: false,
    };

    let executor = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
        effective_threads,
        SchedulingPolicy::Throughput,
    )));
    let kernels = KernelEngine::new(&host, None, Arc::clone(&executor));

    let mut tls = connect_mtls(
        &cfg.coordinator_addr,
        &cfg.server_dns_name,
        cfg.tls_client_config,
    )?;
    let reg_msg = WireMessage::RegisterWorker {
        protocol_version: PROTOCOL_VERSION,
        identity: cfg.identity.sign_registration(),
        capabilities,
    };
    write_message(&mut tls, &reg_msg)?;

    let ack = read_message(&mut tls)?;
    let heartbeat_interval_ms = match ack {
        WireMessage::RegisterAck {
            accepted: true,
            heartbeat_interval_ms,
            ..
        } => heartbeat_interval_ms.max(100),
        WireMessage::RegisterAck {
            accepted: false,
            reason,
            ..
        } => {
            return Err(JxError::Device(format!(
                "coordinator rejected worker '{}': {reason}",
                cfg.worker_id
            )));
        }
        other => {
            return Err(JxError::Device(format!(
                "unexpected handshake response from coordinator: {other:?}"
            )));
        }
    };

    let _ = tls
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(50)));

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    let worker_id = cfg.worker_id.clone();
    let wid_return = worker_id.clone();

    let handle = thread::Builder::new()
        .name(format!("jxvgpu-dist-worker-{worker_id}"))
        .spawn(move || {
            let active_tasks = AtomicUsize::new(0);
            let completed_tasks = AtomicU64::new(0);
            let failed_tasks = AtomicU64::new(0);
            let mut last_hb = Instant::now();
            let hb_interval = Duration::from_millis(heartbeat_interval_ms);
            let mut cancelled: std::collections::HashSet<(u64, u64)> =
                std::collections::HashSet::new();

            while !stop_clone.load(Ordering::Acquire) {
                match read_message(&mut tls) {
                    Ok(WireMessage::ExecuteTask {
                        job_id,
                        task_id,
                        task,
                    }) => {
                        // Cooperative cancel: a task cancelled before it starts is skipped.
                        if cancelled.remove(&(job_id, task_id)) {
                            let _ = write_message(
                                &mut tls,
                                &WireMessage::TaskError {
                                    job_id,
                                    task_id,
                                    worker_id: worker_id.clone(),
                                    error: "task cancelled by coordinator".into(),
                                },
                            );
                            continue;
                        }
                        active_tasks.fetch_add(1, Ordering::Relaxed);
                        let t0 = Instant::now();
                        let result = execute_allowlisted_task(&kernels, task);
                        let exec_us = t0.elapsed().as_micros() as u64;
                        active_tasks.fetch_sub(1, Ordering::Relaxed);

                        let reply = match result {
                            Ok(output) => {
                                completed_tasks.fetch_add(1, Ordering::Relaxed);
                                WireMessage::TaskResult {
                                    job_id,
                                    task_id,
                                    worker_id: worker_id.clone(),
                                    selected_isa: kernels.dispatcher().selected_isa(),
                                    execution_us: exec_us,
                                    output,
                                }
                            }
                            Err(e) => {
                                failed_tasks.fetch_add(1, Ordering::Relaxed);
                                WireMessage::TaskError {
                                    job_id,
                                    task_id,
                                    worker_id: worker_id.clone(),
                                    error: e.to_string(),
                                }
                            }
                        };

                        if write_message(&mut tls, &reply).is_err() {
                            break;
                        }
                        last_hb = Instant::now();
                    }
                    Ok(WireMessage::CancelTask { job_id, task_id }) => {
                        // Remembered so a task that has not started yet is skipped.
                        cancelled.insert((job_id, task_id));
                    }
                    Ok(_) => {}
                    Err(JxError::Io(ref io_err))
                        if io_err.kind() == std::io::ErrorKind::WouldBlock
                            || io_err.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        if last_hb.elapsed() >= hb_interval {
                            let ping = WireMessage::Heartbeat(WorkerTelemetryPing {
                                worker_id: worker_id.clone(),
                                active_tasks: active_tasks.load(Ordering::Relaxed),
                                completed_tasks: completed_tasks.load(Ordering::Relaxed),
                                failed_tasks: failed_tasks.load(Ordering::Relaxed),
                                active_memory_bytes: 0,
                            });
                            if write_message(&mut tls, &ping).is_err() {
                                break;
                            }
                            last_hb = Instant::now();
                        }
                    }
                    Err(_) => break,
                }
            }
        })
        .map_err(|e| JxError::Device(format!("failed to spawn worker thread: {e}")))?;

    Ok(RunningWorker {
        worker_id: wid_return,
        stop_flag,
        thread: Some(handle),
    })
}

/// Strictly executes ONLY allowlisted built-in compute kernels — zero arbitrary code execution.
pub fn execute_allowlisted_task(
    kernels: &KernelEngine,
    task: AllowlistedTask,
) -> JxResult<TaskOutput> {
    task.validate()?;
    match task {
        AllowlistedTask::VectorAddF32 { a, b } => {
            let mut out = vec![0.0f32; a.len()];
            kernels.vec_add_f32(&a, &b, &mut out)?;
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::VectorMulF32 { a, b } => {
            let mut out = vec![0.0f32; a.len()];
            kernels.vec_mul_f32(&a, &b, &mut out)?;
            Ok(TaskOutput::VectorF32(out))
        }
        AllowlistedTask::DotProductF32 { a, b } => {
            let (sum, _) = kernels.dot_f32(&a, &b)?;
            Ok(TaskOutput::ScalarF32(sum))
        }
        AllowlistedTask::MatMulRowBlockF32 {
            m_slice,
            k,
            n,
            a_rows,
            b,
        } => {
            let mut c_rows = vec![0.0f32; m_slice * n];
            kernels.matmul_f32(&a_rows, &b, &mut c_rows, m_slice, k, n)?;
            Ok(TaskOutput::VectorF32(c_rows))
        }
    }
}
