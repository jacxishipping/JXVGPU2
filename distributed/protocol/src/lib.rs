use serde::{Deserialize, Serialize};

use jxvgpu_core::{JxError, JxResult, SimdTier};

pub const PROTOCOL_VERSION: u32 = 1;
/// Hard cap on a single serialized frame (64 MiB) to prevent memory exhaustion DoS over the wire.
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Strictly allowlisted remote compute kernels.
/// Arbitrary code execution is impossible by construction — workers ONLY execute these built-in variants.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum AllowlistedTask {
    /// Coarse-grained partitioned FP32 vector addition: `out[i] = a[i] + b[i]`.
    VectorAddF32 { a: Vec<f32>, b: Vec<f32> },
    /// Coarse-grained partitioned FP32 vector multiplication: `out[i] = a[i] * b[i]`.
    VectorMulF32 { a: Vec<f32>, b: Vec<f32> },
    /// Row-block slice of dense FP32 matrix multiplication: `C_rows[m_slice, n] = A_rows[m_slice, k] * B[k, n]`.
    MatMulRowBlockF32 {
        m_slice: usize,
        k: usize,
        n: usize,
        a_rows: Vec<f32>,
        b: Vec<f32>,
    },
    /// FP32 dot product over a partitioned chunk.
    DotProductF32 { a: Vec<f32>, b: Vec<f32> },
}

impl AllowlistedTask {
    pub fn kernel_name(&self) -> &'static str {
        match self {
            AllowlistedTask::VectorAddF32 { .. } => "vector_add_f32",
            AllowlistedTask::VectorMulF32 { .. } => "vector_mul_f32",
            AllowlistedTask::MatMulRowBlockF32 { .. } => "matmul_row_block_f32",
            AllowlistedTask::DotProductF32 { .. } => "dot_product_f32",
        }
    }

    pub fn validate(&self) -> JxResult<()> {
        match self {
            AllowlistedTask::VectorAddF32 { a, b } | AllowlistedTask::VectorMulF32 { a, b } => {
                if a.len() != b.len() {
                    return Err(JxError::InvalidArgument(
                        "remote vector task slice length mismatch".into(),
                    ));
                }
            }
            AllowlistedTask::DotProductF32 { a, b } => {
                if a.len() != b.len() {
                    return Err(JxError::InvalidArgument(
                        "remote dot product slice length mismatch".into(),
                    ));
                }
            }
            AllowlistedTask::MatMulRowBlockF32 {
                m_slice,
                k,
                n,
                a_rows,
                b,
            } => {
                let exp_a = m_slice
                    .checked_mul(*k)
                    .ok_or_else(|| JxError::InvalidArgument("m_slice * k overflow".into()))?;
                let exp_b = k
                    .checked_mul(*n)
                    .ok_or_else(|| JxError::InvalidArgument("k * n overflow".into()))?;
                if a_rows.len() != exp_a || b.len() != exp_b {
                    return Err(JxError::InvalidArgument(
                        "remote matmul slice dimensions do not match payload".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum TaskOutput {
    VectorF32(Vec<f32>),
    ScalarF32(f32),
}

/// Capabilities advertised by a remote worker node upon registration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerCapabilities {
    pub worker_id: String,
    pub hostname: String,
    pub architecture: String,
    pub os: String,
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub best_simd: SimdTier,
    pub advertised_memory_budget_bytes: u64,
    pub max_worker_threads: usize,
    pub is_physical_gpu: bool,
}

/// Signed worker identity claim verified by the coordinator before granting cluster membership.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SignedWorkerIdentity {
    pub worker_id: String,
    pub public_key_hex: String,
    pub timestamp_unix_secs: u64,
    pub signature_hex: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerTelemetryPing {
    pub worker_id: String,
    pub active_tasks: usize,
    pub completed_tasks: u64,
    pub failed_tasks: u64,
    pub active_memory_bytes: u64,
}

/// Explicit tagged wire messages exchanged over mTLS between Coordinator and Workers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WireMessage {
    /// Worker -> Coordinator: register with signed identity & hardware capabilities.
    RegisterWorker {
        protocol_version: u32,
        identity: SignedWorkerIdentity,
        capabilities: WorkerCapabilities,
    },
    /// Coordinator -> Worker: admission decision.
    RegisterAck {
        accepted: bool,
        reason: String,
        heartbeat_interval_ms: u64,
    },
    /// Worker -> Coordinator: periodic health & telemetry heartbeat.
    Heartbeat(WorkerTelemetryPing),
    /// Coordinator -> Worker: execute an allowlisted compute task.
    ExecuteTask {
        job_id: u64,
        task_id: u64,
        task: AllowlistedTask,
    },
    /// Coordinator -> Worker: cancel an in-flight job/task.
    CancelTask { job_id: u64, task_id: u64 },
    /// Worker -> Coordinator: completed task result.
    TaskResult {
        job_id: u64,
        task_id: u64,
        worker_id: String,
        selected_isa: SimdTier,
        execution_us: u64,
        output: TaskOutput,
    },
    /// Worker -> Coordinator: task execution failure.
    TaskError {
        job_id: u64,
        task_id: u64,
        worker_id: String,
        error: String,
    },
    /// Administrative status request (from CLI `jxvgpu server status` / `worker status`).
    ClusterStatusRequest,
    /// Administrative status response.
    ClusterStatusResponse(ClusterStatusSnapshot),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerNodeStatus {
    pub worker_id: String,
    pub peer_addr: String,
    pub architecture: String,
    pub cpu_model: String,
    pub logical_cores: usize,
    pub best_simd: SimdTier,
    pub memory_budget_bytes: u64,
    pub healthy: bool,
    pub active_tasks: usize,
    pub completed_tasks: u64,
    pub failed_tasks: u64,
    pub last_heartbeat_age_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterStatusSnapshot {
    pub coordinator_bind: String,
    pub mtls_enforced: bool,
    pub total_workers: usize,
    pub healthy_workers: usize,
    pub total_logical_cores: usize,
    pub total_memory_budget_bytes: u64,
    pub jobs_completed: u64,
    pub tasks_reassigned_on_failure: u64,
    pub workers: Vec<WorkerNodeStatus>,
}

/// Encodes a `WireMessage` with a 4-byte big-endian length prefix.
pub fn encode_frame(msg: &WireMessage) -> JxResult<Vec<u8>> {
    let payload = serde_json::to_vec(msg)
        .map_err(|e| JxError::InvalidArgument(format!("failed to serialize WireMessage: {e}")))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(JxError::ResourceLimitExceeded(format!(
            "encoded frame size ({} B) exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES} B)",
            payload.len()
        )));
    }
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a `WireMessage` from a raw JSON payload slice.
pub fn decode_payload(payload: &[u8]) -> JxResult<WireMessage> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(JxError::ResourceLimitExceeded(format!(
            "incoming frame ({} B) exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES} B)",
            payload.len()
        )));
    }
    serde_json::from_slice(payload)
        .map_err(|e| JxError::InvalidArgument(format!("failed to deserialize WireMessage: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_message_framing_and_task_validation() {
        let task = AllowlistedTask::VectorAddF32 {
            a: vec![1.0, 2.0, 3.0],
            b: vec![4.0, 5.0, 6.0],
        };
        assert!(task.validate().is_ok());
        assert_eq!(task.kernel_name(), "vector_add_f32");

        let bad = AllowlistedTask::VectorAddF32 {
            a: vec![1.0],
            b: vec![1.0, 2.0],
        };
        assert!(bad.validate().is_err());

        let msg = WireMessage::ExecuteTask {
            job_id: 7,
            task_id: 42,
            task,
        };
        let frame = encode_frame(&msg).expect("encode");
        let len = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
        assert_eq!(len, frame.len() - 4);
        let decoded = decode_payload(&frame[4..]).expect("decode");
        match decoded {
            WireMessage::ExecuteTask {
                job_id, task_id, ..
            } => {
                assert_eq!(job_id, 7);
                assert_eq!(task_id, 42);
            }
            _ => panic!("wrong decoded variant"),
        }
    }
}
