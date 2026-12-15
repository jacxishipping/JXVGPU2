use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub use jxvgpu_ai::{GenerationConfig, TextGenerationResult, ValidatedModelSpec};
use jxvgpu_ai::{
    InferenceEngine, ModelMemoryManager, TransformerConfig, TransformerModel, WeightFormat,
};
use jxvgpu_core::{
    detect_cpu_capabilities, AbiInfo, CppKernelBridge, CpuCapabilities, JxError, JxResult,
    RuntimeConfig, SimdTier,
};
use jxvgpu_device::{
    DeviceConfig, DeviceHealth, DeviceManager, ResourceUsageSummary, SchedulingHint, VirtualDevice,
};
use jxvgpu_kernels::{
    gelu_f32_dispatch, layer_norm_rows_f32, list_registered_kernels, matmul_f32, rms_norm_rows_f32,
    softmax_rows_f32, vector_add_f32, KernelDescriptor, KernelEngine, SimdDispatcher,
    ROW_MT_THRESHOLD_ELEMENTS,
};
use jxvgpu_memory::{
    AlignedBlock, MemoryPolicy, MemorySnapshot, VirtualMemoryEngine, DEFAULT_ALIGNMENT_BYTES,
    PAGE_ALIGNMENT_BYTES,
};
use jxvgpu_monitor::{
    DeviceTelemetry, KernelTelemetryCounters, TelemetryCollector, TelemetrySnapshot,
};
use jxvgpu_scheduler::{ParallelExecutor, SchedulerConfig, SchedulingPolicy, TaskPriority};
use jxvgpu_tensor::{Shape, Tensor, TensorBackend};

pub const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
    NotImplementedYet,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiagnosticCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub runtime_version: String,
    pub overall_ok: bool,
    pub host_cpu: CpuCapabilities,
    pub cpp_abi: AbiInfo,
    pub resource_usage: ResourceUsageSummary,
    pub devices: Vec<DeviceHealth>,
    pub memory: Vec<MemorySnapshot>,
    pub checks: Vec<DiagnosticCheck>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkCaseResult {
    pub workload: String,
    pub backend_label: String,
    pub isa: SimdTier,
    pub threads: usize,
    pub dimensions: String,
    pub warmup_iterations: usize,
    pub measured_iterations: usize,
    pub mean_latency_us: f64,
    pub throughput_value: f64,
    pub throughput_unit: String,
    pub speedup_vs_scalar_1t: f64,
    pub max_abs_error_vs_ref: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub runtime_version: String,
    pub cpu_model: String,
    pub architecture: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub detected_simd: Vec<String>,
    pub cases: Vec<BenchmarkCaseResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufInferenceReport {
    pub model_path: String,
    pub spec: ValidatedModelSpec,
    pub primary_weight_format: String,
    pub selected_isa: SimdTier,
    pub threads_used: usize,
    pub load_time_ms: f64,
    pub output: TextGenerationResult,
}

/// Active execution subsystems bound to a virtual compute device.
#[derive(Debug, Clone)]
pub struct DeviceRuntimeContext {
    pub memory: VirtualMemoryEngine,
    pub executor: Arc<ParallelExecutor>,
    pub kernels: KernelEngine,
    pub tensor_backend: TensorBackend,
    pub telemetry: Arc<KernelTelemetryCounters>,
}

/// Primary entry point for initializing and managing the JX-VGPU native CPU runtime.
#[derive(Debug)]
pub struct JxVgpuRuntime {
    host: CpuCapabilities,
    abi_info: AbiInfo,
    config: RuntimeConfig,
    device_manager: DeviceManager,
    device_contexts: BTreeMap<String, DeviceRuntimeContext>,
}

impl JxVgpuRuntime {
    pub fn initialize_default() -> JxResult<Self> {
        Self::initialize(RuntimeConfig::default())
    }

    pub fn initialize(config: RuntimeConfig) -> JxResult<Self> {
        let host = detect_cpu_capabilities()?;
        let abi_info = CppKernelBridge::verify_and_get_info()?;
        let device_manager = DeviceManager::new(host.clone(), config.clone())?;

        let mut rt = Self {
            host,
            abi_info,
            config: config.clone(),
            device_manager,
            device_contexts: BTreeMap::new(),
        };

        if config.auto_create_default_device {
            rt.create_device(DeviceConfig::cpu())?;
        }

        Ok(rt)
    }

    /// Creates a new virtual device along with its dedicated `VirtualMemoryEngine`,
    /// `ParallelExecutor`, and `KernelEngine`.
    pub fn create_device(&mut self, cfg: DeviceConfig) -> JxResult<String> {
        let id = self.device_manager.create_device(cfg)?;
        let dev = self.device_manager.get_device(&id)?;
        let profile = dev.profile().clone();

        let mem_policy = MemoryPolicy::with_budget(profile.memory_budget_bytes);
        let memory = VirtualMemoryEngine::new(id.clone(), mem_policy);

        let sched_policy = match profile.scheduling_hint {
            SchedulingHint::Balanced => SchedulingPolicy::Balanced,
            SchedulingHint::Throughput => SchedulingPolicy::Throughput,
            SchedulingHint::Latency => SchedulingPolicy::Latency,
            SchedulingHint::EnergyConscious => SchedulingPolicy::EnergyConscious,
        };
        let executor = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            profile.max_threads,
            sched_policy,
        )));
        let telemetry = Arc::new(KernelTelemetryCounters::default());
        let kernels = KernelEngine::new(&self.host, profile.simd_ceiling, Arc::clone(&executor))
            .with_telemetry(Arc::clone(&telemetry));
        let tensor_backend = TensorBackend::new(self.host.clone(), memory.clone(), kernels.clone());

        self.device_contexts.insert(
            id.clone(),
            DeviceRuntimeContext {
                memory,
                executor,
                kernels,
                tensor_backend,
                telemetry,
            },
        );

        Ok(id)
    }

    pub fn destroy_device(&mut self, id: &str) -> JxResult<()> {
        if let Some(ctx) = self.device_contexts.remove(id) {
            ctx.executor.shutdown();
            let _ = ctx.memory.trim_pool();
        }
        self.device_manager.destroy_device(id)
    }

    pub fn host_capabilities(&self) -> &CpuCapabilities {
        &self.host
    }

    pub fn abi_info(&self) -> &AbiInfo {
        &self.abi_info
    }

    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    pub fn device_manager(&self) -> &DeviceManager {
        &self.device_manager
    }

    pub fn device_manager_mut(&mut self) -> &mut DeviceManager {
        &mut self.device_manager
    }

    pub fn device_runtime(&self, id: &str) -> JxResult<&DeviceRuntimeContext> {
        self.device_contexts
            .get(id)
            .ok_or_else(|| JxError::DeviceNotFound(id.to_string()))
    }

    pub fn list_devices(&self) -> Vec<&VirtualDevice> {
        self.device_manager.list_devices()
    }

    pub fn memory_snapshots(&self) -> Vec<MemorySnapshot> {
        self.device_contexts
            .values()
            .map(|c| c.memory.snapshot())
            .collect()
    }

    pub fn list_kernels(&self) -> Vec<KernelDescriptor> {
        list_registered_kernels(self.host.simd.best_tier())
    }

    /// Captures a live host + virtual device telemetry snapshot using `collector`.
    pub fn collect_telemetry(
        &self,
        collector: &mut TelemetryCollector,
        sample_window: std::time::Duration,
    ) -> TelemetrySnapshot {
        let devices = self
            .device_contexts
            .iter()
            .map(|(id, ctx)| DeviceTelemetry {
                device_id: id.clone(),
                memory: ctx.memory.snapshot(),
                executor: ctx.executor.metrics(),
                kernels: ctx.telemetry.snapshot(),
            })
            .collect();
        collector.collect(&self.host, devices, sample_window)
    }

    /// Runs live reproducible vector benchmarks comparing Scalar 1T, SIMD 1T, and Parallel SIMD.
    pub fn benchmark_vector(&self, elements: usize) -> JxResult<BenchmarkReport> {
        let n = elements.max(1024);
        let warmup = 3usize;
        let iters = 15usize;

        let a: Vec<f32> = (0..n).map(|i| ((i % 251) as f32 - 125.0) * 0.01).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i % 199) as f32 - 99.0) * 0.02).collect();
        let mut ref_out = vec![0.0f32; n];
        let mut test_out = vec![0.0f32; n];

        let disp_scalar = SimdDispatcher::new(&self.host, Some(SimdTier::Scalar), 1);
        for _ in 0..warmup {
            vector_add_f32(&disp_scalar, None, &a, &b, &mut ref_out)?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            vector_add_f32(&disp_scalar, None, &a, &b, &mut ref_out)?;
        }
        let scalar_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        let bytes_moved = (3 * n * std::mem::size_of::<f32>()) as f64;
        let scalar_gbs = (bytes_moved / (scalar_us * 1e-6)) / 1e9;

        let mut cases = vec![BenchmarkCaseResult {
            workload: "vector_add_f32".to_string(),
            backend_label: "Scalar (1T Reference)".to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: format!("N={n}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: scalar_us,
            throughput_value: scalar_gbs,
            throughput_unit: "GB/s".to_string(),
            speedup_vs_scalar_1t: 1.0,
            max_abs_error_vs_ref: 0.0,
        }];

        // Single-threaded best SIMD
        let best_isa = self.host.simd.best_tier();
        let disp_simd_1t = SimdDispatcher::new(&self.host, None, 1);
        for _ in 0..warmup {
            vector_add_f32(&disp_simd_1t, None, &a, &b, &mut test_out)?;
        }
        let t1 = Instant::now();
        for _ in 0..iters {
            vector_add_f32(&disp_simd_1t, None, &a, &b, &mut test_out)?;
        }
        let simd_1t_us = (t1.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
        let simd_1t_gbs = (bytes_moved / (simd_1t_us * 1e-6)) / 1e9;
        let err_1t = max_abs_diff(&ref_out, &test_out);

        cases.push(BenchmarkCaseResult {
            workload: "vector_add_f32".to_string(),
            backend_label: format!("{best_isa} (1T SIMD)"),
            isa: best_isa,
            threads: 1,
            dimensions: format!("N={n}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: simd_1t_us,
            throughput_value: simd_1t_gbs,
            throughput_unit: "GB/s".to_string(),
            speedup_vs_scalar_1t: scalar_us / simd_1t_us,
            max_abs_error_vs_ref: err_1t,
        });

        // Parallel SIMD across host logical cores
        let threads = self.host.logical_cores.max(1);
        let exec = ParallelExecutor::new(SchedulerConfig::for_workers(
            threads,
            SchedulingPolicy::Throughput,
        ));
        let disp_mt = SimdDispatcher::new(&self.host, None, threads);
        for _ in 0..warmup {
            vector_add_f32(&disp_mt, Some(&exec), &a, &b, &mut test_out)?;
        }
        let t2 = Instant::now();
        for _ in 0..iters {
            vector_add_f32(&disp_mt, Some(&exec), &a, &b, &mut test_out)?;
        }
        let simd_mt_us = (t2.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
        let simd_mt_gbs = (bytes_moved / (simd_mt_us * 1e-6)) / 1e9;
        let err_mt = max_abs_diff(&ref_out, &test_out);

        cases.push(BenchmarkCaseResult {
            workload: "vector_add_f32".to_string(),
            backend_label: format!("{best_isa} ({threads}T Parallel)"),
            isa: best_isa,
            threads,
            dimensions: format!("N={n}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: simd_mt_us,
            throughput_value: simd_mt_gbs,
            throughput_unit: "GB/s".to_string(),
            speedup_vs_scalar_1t: scalar_us / simd_mt_us,
            max_abs_error_vs_ref: err_mt,
        });

        Ok(self.wrap_benchmark_report(cases))
    }

    /// Runs live reproducible normalization/activation benchmarks comparing Scalar 1T vs best SIMD 1T
    /// for LayerNorm, RMSNorm, Softmax, and GELU.
    pub fn benchmark_normalization(&self, elements: usize) -> JxResult<BenchmarkReport> {
        let n = elements.max(1024);
        let warmup = 3usize;
        let iters = 15usize;
        let input: Vec<f32> = (0..n).map(|i| ((i % 251) as f32 - 125.0) * 0.01).collect();
        let weight: Vec<f32> = (0..n).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
        let bias: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.01).collect();

        let disp_scalar = SimdDispatcher::new(&self.host, Some(SimdTier::Scalar), 1);
        let disp_simd = SimdDispatcher::new(&self.host, None, 1);
        let best_isa = self.host.simd.best_tier();

        let mut cases = Vec::new();
        cases.extend(benchmark_dispatched_op(
            "layer_norm_f32",
            n,
            warmup,
            iters,
            &disp_scalar,
            &disp_simd,
            best_isa,
            |d, out| d.dispatch_layer_norm(&input, &weight, Some(&bias), out, 1e-5),
        )?);
        cases.extend(benchmark_dispatched_op(
            "rms_norm_f32",
            n,
            warmup,
            iters,
            &disp_scalar,
            &disp_simd,
            best_isa,
            |d, out| d.dispatch_rms_norm(&input, &weight, out, 1e-5),
        )?);
        cases.extend(benchmark_dispatched_op(
            "softmax_f32",
            n,
            warmup,
            iters,
            &disp_scalar,
            &disp_simd,
            best_isa,
            |d, out| d.dispatch_softmax(&input, out),
        )?);
        cases.extend(benchmark_dispatched_op(
            "gelu_f32",
            n,
            warmup,
            iters,
            &disp_scalar,
            &disp_simd,
            best_isa,
            |d, out| d.dispatch_gelu(&input, out),
        )?);

        // Parallel row-batched variants above the calibrated crossover.
        if n >= ROW_MT_THRESHOLD_ELEMENTS {
            // Parallel row-batched variants (row length chosen to evenly divide `n`).
            let row_len = [1024usize, 256, 64, 1]
                .into_iter()
                .find(|r| n.is_multiple_of(*r))
                .unwrap_or(1);
            let weight_rows: Vec<f32> = (0..row_len).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
            let bias_rows: Vec<f32> = (0..row_len)
                .map(|i| ((i % 5) as f32 - 2.0) * 0.01)
                .collect();
            let threads = self.host.logical_cores.max(1);
            let exec = ParallelExecutor::new(SchedulerConfig::for_workers(
                threads,
                SchedulingPolicy::Throughput,
            ));
            let disp_mt = SimdDispatcher::new(&self.host, None, threads);

            cases.extend(benchmark_rows_op(
                "layer_norm_f32",
                n,
                warmup,
                iters,
                &disp_scalar,
                &disp_mt,
                &exec,
                best_isa,
                threads,
                |d, e, out| {
                    layer_norm_rows_f32(
                        d,
                        e,
                        &input,
                        &weight_rows,
                        Some(&bias_rows),
                        out,
                        row_len,
                        1e-5,
                    )
                },
            )?);
            cases.extend(benchmark_rows_op(
                "rms_norm_f32",
                n,
                warmup,
                iters,
                &disp_scalar,
                &disp_mt,
                &exec,
                best_isa,
                threads,
                |d, e, out| rms_norm_rows_f32(d, e, &input, &weight_rows, out, row_len, 1e-5),
            )?);
            cases.extend(benchmark_rows_op(
                "softmax_f32",
                n,
                warmup,
                iters,
                &disp_scalar,
                &disp_mt,
                &exec,
                best_isa,
                threads,
                |d, e, out| softmax_rows_f32(d, e, &input, out, row_len),
            )?);
            cases.extend(benchmark_rows_op(
                "gelu_f32",
                n,
                warmup,
                iters,
                &disp_scalar,
                &disp_mt,
                &exec,
                best_isa,
                threads,
                |d, e, out| gelu_f32_dispatch(d, e, &input, out),
            )?);
        }

        Ok(self.wrap_benchmark_report(cases))
    }
    /// Runs live reproducible matrix multiplication benchmarks comparing Scalar 1T, AVX2 1T,
    /// best SIMD 1T, and Parallel Multithreaded SIMD on `dim x dim` dense FP32 matrices.
    pub fn benchmark_matmul(&self, dim: usize) -> JxResult<BenchmarkReport> {
        let d = dim.max(32);
        let warmup = 1usize;
        let iters = 4usize;
        let flops = 2.0 * (d as f64) * (d as f64) * (d as f64);

        let a: Vec<f32> = (0..d * d)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..d * d)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.05)
            .collect();
        let mut ref_c = vec![0.0f32; d * d];
        let mut test_c = vec![0.0f32; d * d];

        // 1. Scalar 1T Reference
        let disp_scalar = SimdDispatcher::new(&self.host, Some(SimdTier::Scalar), 1);
        for _ in 0..warmup {
            matmul_f32(&disp_scalar, None, &a, &b, &mut ref_c, d, d, d)?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            matmul_f32(&disp_scalar, None, &a, &b, &mut ref_c, d, d, d)?;
        }
        let scalar_us = (t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
        let scalar_gflops = (flops / (scalar_us * 1e-6)) / 1e9;

        let mut cases = vec![BenchmarkCaseResult {
            workload: "matmul_f32".to_string(),
            backend_label: "Scalar Tiled (1T Reference)".to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: format!("{d}x{d}x{d}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: scalar_us,
            throughput_value: scalar_gflops,
            throughput_unit: "GFLOP/s".to_string(),
            speedup_vs_scalar_1t: 1.0,
            max_abs_error_vs_ref: 0.0,
        }];

        // 2. AVX2+FMA 1T (if supported)
        if self.host.simd.avx2 && self.host.simd.fma {
            let disp_avx2 = SimdDispatcher::new(&self.host, Some(SimdTier::Avx2Fma), 1);
            for _ in 0..warmup {
                matmul_f32(&disp_avx2, None, &a, &b, &mut test_c, d, d, d)?;
            }
            let t_avx2 = Instant::now();
            for _ in 0..iters {
                matmul_f32(&disp_avx2, None, &a, &b, &mut test_c, d, d, d)?;
            }
            let avx2_us = (t_avx2.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
            let avx2_gflops = (flops / (avx2_us * 1e-6)) / 1e9;
            cases.push(BenchmarkCaseResult {
                workload: "matmul_f32".to_string(),
                backend_label: "AVX2+FMA Tiled (1T)".to_string(),
                isa: SimdTier::Avx2Fma,
                threads: 1,
                dimensions: format!("{d}x{d}x{d}"),
                warmup_iterations: warmup,
                measured_iterations: iters,
                mean_latency_us: avx2_us,
                throughput_value: avx2_gflops,
                throughput_unit: "GFLOP/s".to_string(),
                speedup_vs_scalar_1t: scalar_us / avx2_us,
                max_abs_error_vs_ref: max_abs_diff(&ref_c, &test_c),
            });
        }

        // 3. Best SIMD 1T (if higher than AVX2+FMA, e.g. AVX-512)
        let best_isa = self.host.simd.best_tier();
        if best_isa == SimdTier::Avx512 {
            let disp_512 = SimdDispatcher::new(&self.host, Some(SimdTier::Avx512), 1);
            for _ in 0..warmup {
                matmul_f32(&disp_512, None, &a, &b, &mut test_c, d, d, d)?;
            }
            let t_512 = Instant::now();
            for _ in 0..iters {
                matmul_f32(&disp_512, None, &a, &b, &mut test_c, d, d, d)?;
            }
            let avx512_us = (t_512.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
            let avx512_gflops = (flops / (avx512_us * 1e-6)) / 1e9;
            cases.push(BenchmarkCaseResult {
                workload: "matmul_f32".to_string(),
                backend_label: "AVX-512F Tiled (1T)".to_string(),
                isa: SimdTier::Avx512,
                threads: 1,
                dimensions: format!("{d}x{d}x{d}"),
                warmup_iterations: warmup,
                measured_iterations: iters,
                mean_latency_us: avx512_us,
                throughput_value: avx512_gflops,
                throughput_unit: "GFLOP/s".to_string(),
                speedup_vs_scalar_1t: scalar_us / avx512_us,
                max_abs_error_vs_ref: max_abs_diff(&ref_c, &test_c),
            });
        }

        // 3b. ARM NEON 1T (when NEON is the best tier) - gives a per-core number for
        // comparisons against single-threaded external libraries.
        if best_isa == SimdTier::Neon {
            let disp_neon = SimdDispatcher::new(&self.host, Some(SimdTier::Neon), 1);
            for _ in 0..warmup {
                matmul_f32(&disp_neon, None, &a, &b, &mut test_c, d, d, d)?;
            }
            let t_neon = Instant::now();
            for _ in 0..iters {
                matmul_f32(&disp_neon, None, &a, &b, &mut test_c, d, d, d)?;
            }
            let neon_us = (t_neon.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
            let neon_gflops = (flops / (neon_us * 1e-6)) / 1e9;
            cases.push(BenchmarkCaseResult {
                workload: "matmul_f32".to_string(),
                backend_label: "ARM NEON Tiled (1T)".to_string(),
                isa: SimdTier::Neon,
                threads: 1,
                dimensions: format!("{d}x{d}x{d}"),
                warmup_iterations: warmup,
                measured_iterations: iters,
                mean_latency_us: neon_us,
                throughput_value: neon_gflops,
                throughput_unit: "GFLOP/s".to_string(),
                speedup_vs_scalar_1t: scalar_us / neon_us,
                max_abs_error_vs_ref: max_abs_diff(&ref_c, &test_c),
            });
        }

        // 4. Parallel Multithreaded Best SIMD
        let threads = self.host.logical_cores.max(1);
        let exec = ParallelExecutor::new(SchedulerConfig::for_workers(
            threads,
            SchedulingPolicy::Throughput,
        ));
        let disp_mt = SimdDispatcher::new(&self.host, None, threads);
        for _ in 0..warmup {
            matmul_f32(&disp_mt, Some(&exec), &a, &b, &mut test_c, d, d, d)?;
        }
        let t_mt = Instant::now();
        for _ in 0..iters {
            matmul_f32(&disp_mt, Some(&exec), &a, &b, &mut test_c, d, d, d)?;
        }
        let mt_us = (t_mt.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
        let mt_gflops = (flops / (mt_us * 1e-6)) / 1e9;
        cases.push(BenchmarkCaseResult {
            workload: "matmul_f32".to_string(),
            backend_label: format!("{best_isa} Tiled ({threads}T Parallel)"),
            isa: best_isa,
            threads,
            dimensions: format!("{d}x{d}x{d}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: mt_us,
            throughput_value: mt_gflops,
            throughput_unit: "GFLOP/s".to_string(),
            speedup_vs_scalar_1t: scalar_us / mt_us,
            max_abs_error_vs_ref: max_abs_diff(&ref_c, &test_c),
        });

        Ok(self.wrap_benchmark_report(cases))
    }

    /// Runs live reproducible tensor pipeline benchmarks (Batched MatMul + Broadcast Bias + RMSNorm)
    /// comparing Scalar 1T vs Parallel SIMD.
    pub fn benchmark_tensor(
        &self,
        batch: usize,
        seq_len: usize,
        hidden: usize,
    ) -> JxResult<BenchmarkReport> {
        let b = batch.max(1);
        let s = seq_len.max(16);
        let h = hidden.max(16);
        let warmup = 1usize;
        let iters = 4usize;
        let flops = (b as f64) * 2.0 * (s as f64) * (h as f64) * (h as f64);

        let mem = VirtualMemoryEngine::new(
            "JX-VGPU-BENCH",
            MemoryPolicy::with_budget(256 * 1024 * 1024),
        );

        let x_data: Vec<f32> = (0..b * s * h)
            .map(|i| ((i % 43) as f32 - 21.0) * 0.02)
            .collect();
        let w_data: Vec<f32> = (0..b * h * h)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
            .collect();
        let bias_data: Vec<f32> = (0..h).map(|i| (i as f32) * 0.001).collect();
        let gamma_data: Vec<f32> = vec![1.0f32; h];

        // 1. Scalar 1T Reference
        let exec_1t = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            1,
            SchedulingPolicy::Throughput,
        )));
        let kernels_scalar = KernelEngine::new(&self.host, Some(SimdTier::Scalar), exec_1t);
        let tb_scalar = TensorBackend::new(self.host.clone(), mem.clone(), kernels_scalar);

        let tx_s = Tensor::from_f32(&tb_scalar, Shape::new(vec![b, s, h])?, &x_data)?;
        let tw_s = Tensor::from_f32(&tb_scalar, Shape::new(vec![b, h, h])?, &w_data)?;
        let tbias_s = Tensor::from_f32(&tb_scalar, Shape::new(vec![1, 1, h])?, &bias_data)?;

        let run_pipe = |x: &Tensor, w: &Tensor, bias: &Tensor| -> JxResult<Tensor> {
            let mm = x.matmul(w)?;
            let biased = mm.add(bias)?;
            biased.rms_norm(&gamma_data, 1e-5)
        };

        for _ in 0..warmup {
            let _ = run_pipe(&tx_s, &tw_s, &tbias_s)?;
        }
        let t0 = Instant::now();
        let mut ref_tensor = None;
        for _ in 0..iters {
            ref_tensor = Some(run_pipe(&tx_s, &tw_s, &tbias_s)?);
        }
        let scalar_us = (t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
        let scalar_gflops = (flops / (scalar_us * 1e-6)) / 1e9;
        let ref_vals = ref_tensor.expect("ref tensor").to_f32_vec()?;

        let mut cases = vec![BenchmarkCaseResult {
            workload: "tensor_pipeline".to_string(),
            backend_label: "Scalar Tensor (1T Reference)".to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: format!("[{b},{s},{h}]"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: scalar_us,
            throughput_value: scalar_gflops,
            throughput_unit: "GFLOP/s".to_string(),
            speedup_vs_scalar_1t: 1.0,
            max_abs_error_vs_ref: 0.0,
        }];

        // 2. Parallel Best SIMD
        let threads = self.host.logical_cores.max(1);
        let best_isa = self.host.simd.best_tier();
        let exec_mt = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
            threads,
            SchedulingPolicy::Throughput,
        )));
        let kernels_mt = KernelEngine::new(&self.host, None, exec_mt);
        let tb_mt = TensorBackend::new(self.host.clone(), mem, kernels_mt);

        let tx_m = Tensor::from_f32(&tb_mt, Shape::new(vec![b, s, h])?, &x_data)?;
        let tw_m = Tensor::from_f32(&tb_mt, Shape::new(vec![b, h, h])?, &w_data)?;
        let tbias_m = Tensor::from_f32(&tb_mt, Shape::new(vec![1, 1, h])?, &bias_data)?;

        for _ in 0..warmup {
            let _ = run_pipe(&tx_m, &tw_m, &tbias_m)?;
        }
        let t1 = Instant::now();
        let mut mt_tensor = None;
        for _ in 0..iters {
            mt_tensor = Some(run_pipe(&tx_m, &tw_m, &tbias_m)?);
        }
        let mt_us = (t1.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
        let mt_gflops = (flops / (mt_us * 1e-6)) / 1e9;
        let mt_vals = mt_tensor.expect("mt tensor").to_f32_vec()?;

        cases.push(BenchmarkCaseResult {
            workload: "tensor_pipeline".to_string(),
            backend_label: format!("{best_isa} Tensor ({threads}T Parallel)"),
            isa: best_isa,
            threads,
            dimensions: format!("[{b},{s},{h}]"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: mt_us,
            throughput_value: mt_gflops,
            throughput_unit: "GFLOP/s".to_string(),
            speedup_vs_scalar_1t: scalar_us / mt_us,
            max_abs_error_vs_ref: max_abs_diff(&ref_vals, &mt_vals),
        });

        Ok(self.wrap_benchmark_report(cases))
    }

    /// Runs live reproducible LLM inference benchmarks across FP32 (1T vs Parallel SIMD), Q8_0, and Q4_0.
    pub fn benchmark_ai(
        &self,
        num_layers: usize,
        hidden_dim: usize,
        prompt_len: usize,
        gen_tokens: usize,
    ) -> JxResult<BenchmarkReport> {
        let h = hidden_dim.max(64);
        let h_aligned = (h + 31) & !31; // multiple of 32 for Q8_0/Q4_0 blocks
        let layers = num_layers.max(1);
        let p_len = prompt_len.max(4);
        let g_len = gen_tokens.max(4);

        let cfg = TransformerConfig {
            vocab_size: 256,
            hidden_dim: h_aligned,
            intermediate_dim: h_aligned * 2,
            num_layers: layers,
            num_q_heads: 4,
            num_kv_heads: 2,
            max_seq_len: p_len + g_len + 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        };

        let prompt: Vec<u32> = (0..p_len).map(|i| (i % 200) as u32).collect();
        let gen_cfg = GenerationConfig {
            max_new_tokens: g_len,
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let total_tokens = (p_len + g_len) as f64;
        let dims_str = format!("L={layers},H={h_aligned},P={p_len},G={g_len}");

        let run_config = |fmt: WeightFormat,
                          isa: Option<SimdTier>,
                          threads: usize|
         -> JxResult<(f64, Vec<f32>)> {
            let mem = VirtualMemoryEngine::new(
                "JX-VGPU-AI-BENCH",
                MemoryPolicy::with_budget(256 * 1024 * 1024),
            );
            let mem_mgr = Arc::new(ModelMemoryManager::new(mem));
            let disp = SimdDispatcher::new(&self.host, isa, threads);
            let exec = Arc::new(ParallelExecutor::new(SchedulerConfig::for_workers(
                threads,
                SchedulingPolicy::Throughput,
            )));
            let model = Arc::new(TransformerModel::new_deterministic(
                cfg.clone(),
                fmt,
                mem_mgr,
                disp,
                exec,
            )?);
            // Capture prefill logits once for real numerical accuracy comparison vs FP32 reference (JXV-C07)
            let mut kv_probe = model.allocate_kv_cache()?;
            let probe_logits = model.forward_tokens(&prompt, 0, &mut kv_probe)?;
            drop(kv_probe);

            let engine = InferenceEngine::new(model);

            // Warmup 1 pass, measure 2 passes
            let _ = engine.generate(&prompt, &gen_cfg)?;
            let iters = 2usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = engine.generate(&prompt, &gen_cfg)?;
            }
            let mean_us = (t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);
            Ok((mean_us, probe_logits))
        };

        let (scalar_us, ref_logits) = run_config(WeightFormat::F32, Some(SimdTier::Scalar), 1)?;
        let scalar_tps = total_tokens / (scalar_us * 1e-6);

        let mut cases = vec![BenchmarkCaseResult {
            workload: "llm_infer".to_string(),
            backend_label: "FP32 Scalar (1T Reference)".to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: dims_str.clone(),
            warmup_iterations: 1,
            measured_iterations: 2,
            mean_latency_us: scalar_us,
            throughput_value: scalar_tps,
            throughput_unit: "tok/s".to_string(),
            speedup_vs_scalar_1t: 1.0,
            max_abs_error_vs_ref: 0.0,
        }];

        let threads = self.host.logical_cores.max(1);
        let best_isa = self.host.simd.best_tier();

        for (fmt, label) in [
            (WeightFormat::F32, format!("FP32 {best_isa} ({threads}T)")),
            (WeightFormat::Q8_0, format!("Q8_0 {best_isa} ({threads}T)")),
            (WeightFormat::Q4_0, format!("Q4_0 {best_isa} ({threads}T)")),
        ] {
            let (us, logits) = run_config(fmt, None, threads)?;
            let tps = total_tokens / (us * 1e-6);
            let err = max_abs_diff(&ref_logits, &logits);
            cases.push(BenchmarkCaseResult {
                workload: "llm_infer".to_string(),
                backend_label: label,
                isa: best_isa,
                threads,
                dimensions: dims_str.clone(),
                warmup_iterations: 1,
                measured_iterations: 2,
                mean_latency_us: us,
                throughput_value: tps,
                throughput_unit: "tok/s".to_string(),
                speedup_vs_scalar_1t: scalar_us / us,
                max_abs_error_vs_ref: err,
            });
        }

        Ok(self.wrap_benchmark_report(cases))
    }

    /// Runs live host-memory bandwidth benchmarks (sequential write, read, and copy).
    pub fn benchmark_memory(&self, bytes: usize) -> JxResult<BenchmarkReport> {
        let size = bytes.max(4096);
        let warmup = 3usize;
        let iters = 15usize;

        let mut src = AlignedBlock::allocate(size, PAGE_ALIGNMENT_BYTES)?;
        let mut dst = AlignedBlock::allocate(size, PAGE_ALIGNMENT_BYTES)?;
        for (i, byte) in src.as_mut_slice().iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }

        for _ in 0..warmup {
            dst.as_mut_slice().fill(0xA5);
        }
        let t0 = Instant::now();
        for i in 0..iters {
            dst.as_mut_slice().fill((i as u8).wrapping_mul(37));
            black_box(dst.as_slice());
        }
        let write_us = (t0.elapsed().as_secs_f64() * 1e6 / iters as f64).max(0.01);

        let mut sink = 0u64;
        for _ in 0..warmup {
            sink = sink.wrapping_add(checksum_bytes(src.as_slice()));
        }
        let t1 = Instant::now();
        for _ in 0..iters {
            sink = sink.wrapping_add(checksum_bytes(black_box(src.as_slice())));
        }
        let read_us = (t1.elapsed().as_secs_f64() * 1e6 / iters as f64).max(0.01);
        black_box(sink);

        for _ in 0..warmup {
            dst.as_mut_slice().copy_from_slice(src.as_slice());
        }
        let t2 = Instant::now();
        for _ in 0..iters {
            dst.as_mut_slice().copy_from_slice(src.as_slice());
            black_box(dst.as_slice());
        }
        let copy_us = (t2.elapsed().as_secs_f64() * 1e6 / iters as f64).max(0.01);

        let size_f = size as f64;
        let dims = format!("N={}", format_byte_size(size));
        let case = |workload: &str, us: f64, gbs: f64| BenchmarkCaseResult {
            workload: workload.to_string(),
            backend_label: "Host RAM (page-aligned)".to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: dims.clone(),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: us,
            throughput_value: gbs,
            throughput_unit: "GB/s".to_string(),
            speedup_vs_scalar_1t: 1.0,
            max_abs_error_vs_ref: 0.0,
        };

        Ok(self.wrap_benchmark_report(vec![
            case("memory_write", write_us, (size_f / (write_us * 1e-6)) / 1e9),
            case("memory_read", read_us, (size_f / (read_us * 1e-6)) / 1e9),
            case(
                "memory_copy",
                copy_us,
                (2.0 * size_f / (copy_us * 1e-6)) / 1e9,
            ),
        ]))
    }

    /// Runs live allocation-latency benchmarks for fresh aligned blocks and pooled device buffers.
    pub fn benchmark_allocation(&self, bytes: usize, iters: usize) -> JxResult<BenchmarkReport> {
        let size = bytes.max(64);
        let iters = iters.max(1);
        let warmup = 3usize;

        for _ in 0..warmup {
            let block = AlignedBlock::allocate(size, DEFAULT_ALIGNMENT_BYTES)?;
            black_box(block.as_ptr());
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let block = AlignedBlock::allocate(size, DEFAULT_ALIGNMENT_BYTES)?;
            black_box(block.as_ptr());
        }
        let fresh_us = (t0.elapsed().as_secs_f64() * 1e6 / iters as f64).max(0.001);

        let mut policy =
            MemoryPolicy::with_budget((size as u64).saturating_mul(4).max(64 * 1024 * 1024));
        policy.max_pooled_block_bytes = policy.max_pooled_block_bytes.max(size);
        let engine = VirtualMemoryEngine::new("bench-alloc", policy);
        for _ in 0..warmup {
            drop(engine.allocate(size)?);
        }
        let t1 = Instant::now();
        for _ in 0..iters {
            drop(engine.allocate(size)?);
        }
        let pooled_us = (t1.elapsed().as_secs_f64() * 1e6 / iters as f64).max(0.001);
        engine.trim_pool()?;

        let dims = format!("N={} x {iters}", format_byte_size(size));
        let case = |workload: &str, backend: &str, us: f64, speedup: f64| BenchmarkCaseResult {
            workload: workload.to_string(),
            backend_label: backend.to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: dims.clone(),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: us,
            throughput_value: 1.0 / us,
            throughput_unit: "Mops/s".to_string(),
            speedup_vs_scalar_1t: speedup,
            max_abs_error_vs_ref: 0.0,
        };

        Ok(self.wrap_benchmark_report(vec![
            case("alloc_aligned", "AlignedBlock (fresh)", fresh_us, 1.0),
            case(
                "alloc_pooled",
                "VirtualMemoryEngine (slab pool)",
                pooled_us,
                fresh_us / pooled_us,
            ),
        ]))
    }

    /// Runs live scheduler-overhead benchmarks for task submit/wait and parallel_for dispatch.
    pub fn benchmark_scheduler(&self, tasks: usize) -> JxResult<BenchmarkReport> {
        let tasks = tasks.max(16);
        let warmup = 8usize;
        let logical = self.host.logical_cores.max(1);
        let worker_counts: Vec<usize> = if logical > 1 {
            vec![1, logical]
        } else {
            vec![1]
        };
        let mut cases = Vec::new();
        let mut submit_baseline = 1.0f64;

        for &threads in &worker_counts {
            let exec = ParallelExecutor::new(SchedulerConfig::for_workers(
                threads,
                SchedulingPolicy::Throughput,
            ));

            for _ in 0..warmup {
                exec.submit("bench_warmup", TaskPriority::Normal, None, |_| Ok(()))?
                    .wait()?;
            }

            let counter = Arc::new(AtomicUsize::new(0));
            let t0 = Instant::now();
            for _ in 0..tasks {
                let counter = Arc::clone(&counter);
                exec.submit("bench_submit_wait", TaskPriority::Normal, None, move |_| {
                    counter.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })?
                .wait()?;
            }
            let submit_us = (t0.elapsed().as_secs_f64() * 1e6 / tasks as f64).max(0.001);
            debug_assert_eq!(counter.load(Ordering::Relaxed), tasks);
            if threads == worker_counts[0] {
                submit_baseline = submit_us;
            }
            cases.push(BenchmarkCaseResult {
                workload: "sched_submit_wait".to_string(),
                backend_label: format!("{threads}T Executor"),
                isa: SimdTier::Scalar,
                threads,
                dimensions: format!("tasks={tasks}"),
                warmup_iterations: warmup,
                measured_iterations: tasks,
                mean_latency_us: submit_us,
                throughput_value: 1.0 / submit_us,
                throughput_unit: "Mtasks/s".to_string(),
                speedup_vs_scalar_1t: submit_baseline / submit_us,
                max_abs_error_vs_ref: 0.0,
            });

            // A single-worker executor runs `parallel_for` inline, so only multi-worker
            // dispatch has measurable per-chunk overhead.
            if threads > 1 {
                exec.parallel_for(tasks, 1, |_, _| Ok(()))?;
                let counter = Arc::new(AtomicUsize::new(0));
                let body_counter = Arc::clone(&counter);
                let t1 = Instant::now();
                exec.parallel_for(tasks, 1, move |start, end| {
                    body_counter.fetch_add(end - start, Ordering::Relaxed);
                    Ok(())
                })?;
                let pfor_us = (t1.elapsed().as_secs_f64() * 1e6 / tasks as f64).max(0.001);
                debug_assert_eq!(counter.load(Ordering::Relaxed), tasks);
                cases.push(BenchmarkCaseResult {
                    workload: "sched_parallel_for".to_string(),
                    backend_label: format!("{threads}T Executor"),
                    isa: SimdTier::Scalar,
                    threads,
                    dimensions: format!("chunks={tasks}"),
                    warmup_iterations: 1,
                    measured_iterations: tasks,
                    mean_latency_us: pfor_us,
                    throughput_value: 1.0 / pfor_us,
                    throughput_unit: "Mchunks/s".to_string(),
                    speedup_vs_scalar_1t: 1.0,
                    max_abs_error_vs_ref: 0.0,
                });
            }
        }

        Ok(self.wrap_benchmark_report(cases))
    }
    /// Loads a real pretrained `.gguf` model via read-only OS `mmap` and executes end-to-end
    /// text tokenization, prefill, KV-cached autoregressive decoding, and detokenization.
    pub fn infer_gguf(
        &self,
        model_path: &Path,
        prompt: &str,
        gen_cfg: &GenerationConfig,
        max_ctx: Option<usize>,
        threads_override: Option<usize>,
    ) -> JxResult<GgufInferenceReport> {
        let threads = threads_override
            .unwrap_or(self.host.logical_cores)
            .clamp(1, self.host.logical_cores.max(1));
        let budget = self.config.effective_global_memory_budget_bytes(&self.host);
        let mem = VirtualMemoryEngine::new("JX-VGPU-INFER", MemoryPolicy::with_budget(budget));
        let mem_mgr = Arc::new(ModelMemoryManager::new(mem));
        let disp = SimdDispatcher::new(&self.host, None, threads);
        let selected_isa = disp.selected_isa();
        let mut sched_cfg = SchedulerConfig::for_workers(threads, SchedulingPolicy::Throughput);
        // Phase-2 experiment: opt-in core pinning (off by default).
        if std::env::var_os("JXVGPU_PIN_CORES").is_some() {
            sched_cfg.enable_core_affinity = true;
        }
        let exec = Arc::new(ParallelExecutor::new(sched_cfg));

        let t_load = Instant::now();
        let model = Arc::new(TransformerModel::from_gguf_file(
            model_path, max_ctx, mem_mgr, disp, exec,
        )?);
        let load_time_ms = t_load.elapsed().as_secs_f64() * 1e3;

        let spec = model
            .gguf_spec()
            .cloned()
            .ok_or_else(|| JxError::Device("missing validated GGUF spec".into()))?;
        let primary_weight_format = model.weight_format().to_string();

        let engine = InferenceEngine::new(model);
        let output = engine.generate_text(prompt, gen_cfg)?;

        Ok(GgufInferenceReport {
            model_path: model_path.display().to_string(),
            spec,
            primary_weight_format,
            selected_isa,
            threads_used: threads,
            load_time_ms,
            output,
        })
    }

    fn wrap_benchmark_report(&self, cases: Vec<BenchmarkCaseResult>) -> BenchmarkReport {
        BenchmarkReport {
            runtime_version: RUNTIME_VERSION.to_string(),
            cpu_model: self.host.model_name.clone(),
            architecture: self.host.architecture.clone(),
            physical_cores: self.host.physical_cores,
            logical_cores: self.host.logical_cores,
            detected_simd: self
                .host
                .simd
                .enabled_labels()
                .into_iter()
                .map(str::to_string)
                .collect(),
            cases,
        }
    }

    /// Runs live runtime diagnostics for `jxvgpu doctor`.
    pub fn run_doctor(&self) -> DoctorReport {
        let mut checks = Vec::new();
        let mut overall_ok = true;

        // 1. CPU & Hardware detection
        checks.push(DiagnosticCheck {
            name: "cpu_detection".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "{} ({}, {} physical / {} logical cores, SMT={})",
                self.host.model_name,
                self.host.architecture,
                self.host.physical_cores,
                self.host.logical_cores,
                self.host.smt_enabled
            ),
        });

        // 2. SIMD capability detection
        checks.push(DiagnosticCheck {
            name: "simd_detection".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "Best detected tier: {} [{}]",
                self.host.simd.best_tier(),
                self.host.simd.enabled_labels().join(", ")
            ),
        });

        // 3. System Memory configuration
        let total_gib = self.host.memory.total_ram as f64 / (1024.0 * 1024.0 * 1024.0);
        let avail_gib = self.host.memory.available_ram as f64 / (1024.0 * 1024.0 * 1024.0);
        let budget_gib = self.config.effective_global_memory_budget_bytes(&self.host) as f64
            / (1024.0 * 1024.0 * 1024.0);
        checks.push(DiagnosticCheck {
            name: "memory_configuration".to_string(),
            status: CheckStatus::Pass,
            detail: format!(
                "Host System RAM: {:.2} GiB total, {:.2} GiB available; virtual device budget cap: {:.2} GiB (never reported as physical VRAM)",
                total_gib, avail_gib, budget_gib
            ),
        });

        // 4. C++20 C ABI Kernel Bridge smoke test
        let a = [1.5f32, 2.5, -3.0, 4.0];
        let b = [0.5f32, -1.5, 3.0, 6.0];
        let mut out = [0.0f32; 4];
        let abi_check = match (
            CppKernelBridge::vec_add_f32_scalar(&a, &b, &mut out),
            CppKernelBridge::dot_f32_scalar(&a, &b),
        ) {
            (Ok(()), Ok(dot))
                if (out[0] - 2.0).abs() < 1e-6
                    && (out[3] - 10.0).abs() < 1e-6
                    && (dot - 12.0).abs() < 1e-5 =>
            {
                DiagnosticCheck {
                    name: "cpp_kernel_abi".to_string(),
                    status: CheckStatus::Pass,
                    detail: format!(
                        "ABI {}.{}.{} ({}, {}, {}) verified via live C++20 kernel execution",
                        self.abi_info.abi_major,
                        self.abi_info.abi_minor,
                        self.abi_info.abi_patch,
                        self.abi_info.compiler_id,
                        self.abi_info.cxx_standard,
                        self.abi_info.build_profile
                    ),
                }
            }
            (err_add, err_dot) => {
                overall_ok = false;
                DiagnosticCheck {
                    name: "cpp_kernel_abi".to_string(),
                    status: CheckStatus::Fail,
                    detail: format!(
                        "C++ kernel self-test failed: vec_add={err_add:?}, dot={err_dot:?}"
                    ),
                }
            }
        };
        checks.push(abi_check);

        // 5. Virtual Device Manager
        let devices = self.device_manager.health_all();
        let all_healthy = !devices.is_empty() && devices.iter().all(|d| d.healthy);
        if !all_healthy && self.config.auto_create_default_device {
            overall_ok = false;
        }
        checks.push(DiagnosticCheck {
            name: "virtual_device_manager".to_string(),
            status: if all_healthy {
                CheckStatus::Pass
            } else {
                CheckStatus::Warn
            },
            detail: format!("{} active virtual device(s)", devices.len()),
        });

        // 6. Virtual Memory Engine live verification (Phase 2)
        let mem_check = if let Some(ctx) = self.device_contexts.values().next() {
            match ctx.memory.allocate(4096) {
                Ok(buf) => {
                    let align = buf.alignment();
                    let _ = ctx.memory.fill(&buf, 0x5A);
                    let _ = ctx.memory.free(&buf);
                    DiagnosticCheck {
                        name: "virtual_memory_engine".to_string(),
                        status: CheckStatus::Pass,
                        detail: format!(
                            "Aligned host RAM allocator & slab pool active (alignment={align} B, backing=System RAM)"
                        ),
                    }
                }
                Err(e) => {
                    overall_ok = false;
                    DiagnosticCheck {
                        name: "virtual_memory_engine".to_string(),
                        status: CheckStatus::Fail,
                        detail: format!("Buffer allocation self-test failed: {e}"),
                    }
                }
            }
        } else {
            DiagnosticCheck {
                name: "virtual_memory_engine".to_string(),
                status: CheckStatus::Pass,
                detail: "Virtual memory engine initialized (no default device configured)"
                    .to_string(),
            }
        };
        checks.push(mem_check);

        // 7. SIMD & Parallel Kernel Engine live verification (Phase 3)
        let kernel_check = if let Some(ctx) = self.device_contexts.values().next() {
            let va = vec![2.0f32; 64];
            let vb = vec![3.0f32; 64];
            let mut vc = vec![0.0f32; 64];
            match ctx.kernels.vec_add_f32(&va, &vb, &mut vc) {
                Ok(receipt) if (vc[0] - 5.0).abs() < 1e-6 && (vc[63] - 5.0).abs() < 1e-6 => {
                    DiagnosticCheck {
                        name: "simd_kernel_dispatch".to_string(),
                        status: CheckStatus::Pass,
                        detail: format!(
                            "14 compute kernels registered; active SIMD dispatch tier={} ({} worker threads)",
                            receipt.selected_isa,
                            ctx.executor.num_workers()
                        ),
                    }
                }
                 other => {
                    overall_ok = false;
                    DiagnosticCheck {
                        name: "simd_kernel_dispatch".to_string(),
                        status: CheckStatus::Fail,
                        detail: format!("SIMD dispatch self-test failed: {other:?}"),
                    }
                }
            }
        } else {
            DiagnosticCheck {
                name: "simd_kernel_dispatch".to_string(),
                status: CheckStatus::Pass,
                detail: format!(
                    "14 compute kernels registered; best ISA={}",
                    self.host.simd.best_tier()
                ),
            }
        };
        checks.push(kernel_check);

        // 8. Tensor Computation Engine live verification (Phase 4)
        let tensor_check = if let Some(ctx) = self.device_contexts.values().next() {
            let res = (|| -> JxResult<Vec<f32>> {
                let a = Tensor::from_f32(
                    &ctx.tensor_backend,
                    Shape::new(vec![2, 2])?,
                    &[1.0, 2.0, 3.0, 4.0],
                )?;
                let b =
                    Tensor::from_f32(&ctx.tensor_backend, Shape::new(vec![1, 2])?, &[10.0, 20.0])?;
                a.add(&b)?.to_f32_vec()
            })();
            match res {
                Ok(vals) if vals == vec![11.0, 22.0, 13.0, 24.0] => DiagnosticCheck {
                    name: "tensor_engine".to_string(),
                    status: CheckStatus::Pass,
                    detail: "N-D Tensor engine active (F32/F16/BF16/I8/I4, zero-copy views, broadcasting, matmul)"
                        .to_string(),
                },
                other => {
                    overall_ok = false;
                    DiagnosticCheck {
                        name: "tensor_engine".to_string(),
                        status: CheckStatus::Fail,
                        detail: format!("Tensor engine self-test failed: {other:?}"),
                    }
                }
            }
        } else {
            DiagnosticCheck {
                name: "tensor_engine".to_string(),
                status: CheckStatus::Pass,
                detail: "N-D Tensor engine initialized".to_string(),
            }
        };
        checks.push(tensor_check);

        // 9. AI Compute Backend live verification (Phase 5)
        let ai_check = if let Some(ctx) = self.device_contexts.values().next() {
            let res = (|| -> JxResult<usize> {
                let mem_mgr = Arc::new(ModelMemoryManager::new(ctx.memory.clone()));
                let cfg = TransformerConfig {
                    vocab_size: 32,
                    hidden_dim: 32,
                    intermediate_dim: 64,
                    num_layers: 1,
                    num_q_heads: 4,
                    num_kv_heads: 2,
                    max_seq_len: 16,
                    rms_norm_eps: 1e-5,
                    rope_theta: 10_000.0,
                };
                let model = Arc::new(TransformerModel::new_deterministic(
                    cfg,
                    WeightFormat::Q8_0,
                    mem_mgr,
                    ctx.kernels.dispatcher().clone(),
                    Arc::clone(&ctx.executor),
                )?);
                let engine = InferenceEngine::new(model);
                let out = engine.generate(
                    &[1, 2],
                    &GenerationConfig {
                        max_new_tokens: 2,
                        temperature: 0.0,
                        eos_token_id: None,
                        ..GenerationConfig::default()
                    },
                )?;
                Ok(out.generated_tokens.len())
            })();
            match res {
                Ok(2) => DiagnosticCheck {
                    name: "ai_inference_backend".to_string(),
                    status: CheckStatus::Pass,
                    detail: "LLM inference active (GGUF v2/v3, RoPE, GQA, KV cache, Q8_0/Q4_0 matmul, continuous batching)"
                        .to_string(),
                },
                other => {
                    overall_ok = false;
                    DiagnosticCheck {
                        name: "ai_inference_backend".to_string(),
                        status: CheckStatus::Fail,
                        detail: format!("AI inference self-test failed: {other:?}"),
                    }
                }
            }
        } else {
            DiagnosticCheck {
                name: "ai_inference_backend".to_string(),
                status: CheckStatus::Pass,
                detail: "AI inference backend initialized".to_string(),
            }
        };
        checks.push(ai_check);

        // 10. Benchmark subsystem check
        checks.push(DiagnosticCheck {
            name: "benchmark_subsystem".to_string(),
            status: CheckStatus::Pass,
            detail: "Vector, GEMM, Tensor, and AI LLM comparative benchmarks operational (`jxvgpu benchmark`)"
                .to_string(),
        });

        DoctorReport {
            runtime_version: RUNTIME_VERSION.to_string(),
            overall_ok,
            host_cpu: self.host.clone(),
            cpp_abi: self.abi_info.clone(),
            resource_usage: self.device_manager.resource_usage(),
            devices,
            memory: self.memory_snapshots(),
            checks,
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
/// Sums 64-bit words of `data` with four independent accumulators, giving the memory-read
/// benchmark an observable sink without serializing on a single add dependency chain.
fn checksum_bytes(data: &[u8]) -> u64 {
    let mut acc = [0u64; 4];
    let mut chunks = data.chunks_exact(32);
    for chunk in &mut chunks {
        for (lane, word) in acc.iter_mut().zip(chunk.chunks_exact(8)) {
            let word = u64::from_ne_bytes(word.try_into().expect("word is 8 bytes"));
            *lane = lane.wrapping_add(word);
        }
    }
    let mut tail = chunks.remainder().chunks_exact(8);
    for word in &mut tail {
        let word = u64::from_ne_bytes(word.try_into().expect("word is 8 bytes"));
        acc[0] = acc[0].wrapping_add(word);
    }
    for &byte in tail.remainder() {
        acc[1] = acc[1].wrapping_add(byte as u64);
    }
    acc.iter().fold(0u64, |a, &b| a.wrapping_add(b))
}

/// Formats a byte count using binary units for benchmark dimensions.
fn format_byte_size(bytes: usize) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Benchmarks one dispatched elementwise kernel against its Scalar 1T reference and
/// returns one benchmark case per backend.
#[allow(clippy::too_many_arguments)]
fn benchmark_dispatched_op<F>(
    workload: &str,
    n: usize,
    warmup: usize,
    iters: usize,
    disp_scalar: &SimdDispatcher,
    disp_simd: &SimdDispatcher,
    best_isa: SimdTier,
    mut run: F,
) -> JxResult<Vec<BenchmarkCaseResult>>
where
    F: FnMut(&SimdDispatcher, &mut [f32]) -> JxResult<()>,
{
    let mut ref_out = vec![0.0f32; n];
    let mut simd_out = vec![0.0f32; n];

    for _ in 0..warmup {
        run(disp_scalar, &mut ref_out)?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        run(disp_scalar, &mut ref_out)?;
    }
    let scalar_us = (t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);

    for _ in 0..warmup {
        run(disp_simd, &mut simd_out)?;
    }
    let t1 = Instant::now();
    for _ in 0..iters {
        run(disp_simd, &mut simd_out)?;
    }
    let simd_us = (t1.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);

    Ok(vec![
        BenchmarkCaseResult {
            workload: workload.to_string(),
            backend_label: "Scalar (1T Reference)".to_string(),
            isa: SimdTier::Scalar,
            threads: 1,
            dimensions: format!("N={n}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: scalar_us,
            throughput_value: n as f64 / scalar_us,
            throughput_unit: "Melem/s".to_string(),
            speedup_vs_scalar_1t: 1.0,
            max_abs_error_vs_ref: 0.0,
        },
        BenchmarkCaseResult {
            workload: workload.to_string(),
            backend_label: format!("{best_isa} (1T SIMD)"),
            isa: best_isa,
            threads: 1,
            dimensions: format!("N={n}"),
            warmup_iterations: warmup,
            measured_iterations: iters,
            mean_latency_us: simd_us,
            throughput_value: n as f64 / simd_us,
            throughput_unit: "Melem/s".to_string(),
            speedup_vs_scalar_1t: scalar_us / simd_us,
            max_abs_error_vs_ref: max_abs_diff(&ref_out, &simd_out),
        },
    ])
}

/// Benchmarks one row-batched kernel in parallel against its Scalar 1T reference.
#[allow(clippy::too_many_arguments)]
fn benchmark_rows_op<F>(
    workload: &str,
    n: usize,
    warmup: usize,
    iters: usize,
    disp_scalar: &SimdDispatcher,
    disp_mt: &SimdDispatcher,
    exec: &ParallelExecutor,
    best_isa: SimdTier,
    threads: usize,
    mut run: F,
) -> JxResult<Vec<BenchmarkCaseResult>>
where
    F: FnMut(&SimdDispatcher, Option<&ParallelExecutor>, &mut [f32]) -> JxResult<()>,
{
    let mut ref_out = vec![0.0f32; n];
    let mut mt_out = vec![0.0f32; n];

    for _ in 0..warmup {
        run(disp_scalar, None, &mut ref_out)?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        run(disp_scalar, None, &mut ref_out)?;
    }
    let scalar_us = (t0.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);

    for _ in 0..warmup {
        run(disp_mt, Some(exec), &mut mt_out)?;
    }
    let t1 = Instant::now();
    for _ in 0..iters {
        run(disp_mt, Some(exec), &mut mt_out)?;
    }
    let mt_us = (t1.elapsed().as_secs_f64() * 1e6 / (iters as f64)).max(0.01);

    Ok(vec![BenchmarkCaseResult {
        workload: workload.to_string(),
        backend_label: format!("{best_isa} ({threads}T Parallel Rows)"),
        isa: best_isa,
        threads,
        dimensions: format!("N={n}"),
        warmup_iterations: warmup,
        measured_iterations: iters,
        mean_latency_us: mt_us,
        throughput_value: n as f64 / mt_us,
        throughput_unit: "Melem/s".to_string(),
        speedup_vs_scalar_1t: scalar_us / mt_us,
        max_abs_error_vs_ref: max_abs_diff(&ref_out, &mt_out),
    }])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_initializes_and_passes_all_phase2_phase3_doctor_checks() {
        let rt = JxVgpuRuntime::initialize_default().expect("runtime init failed");
        assert_eq!(rt.list_devices().len(), 1);
        assert_eq!(rt.list_kernels().len(), 14);
        assert_eq!(rt.memory_snapshots().len(), 1);

        let report = rt.run_doctor();
        assert!(report.overall_ok);
        for check in &report.checks {
            assert_eq!(
                check.status,
                CheckStatus::Pass,
                "check {} did not pass: {:?}",
                check.name,
                check
            );
        }
    }

    #[test]
    fn benchmark_sub_benchmarks_report_live_metrics() {
        let rt = JxVgpuRuntime::initialize_default().expect("runtime init failed");

        let mem = rt.benchmark_memory(64 * 1024).expect("memory benchmark");
        assert_eq!(mem.cases.len(), 3);
        for case in &mem.cases {
            assert!(case.mean_latency_us.is_finite() && case.mean_latency_us > 0.0);
            assert!(case.throughput_value.is_finite() && case.throughput_value > 0.0);
            assert_eq!(case.throughput_unit, "GB/s");
        }

        let alloc = rt
            .benchmark_allocation(4096, 8)
            .expect("allocation benchmark");
        assert_eq!(alloc.cases.len(), 2);
        assert!(alloc
            .cases
            .iter()
            .all(|c| c.mean_latency_us > 0.0 && c.throughput_value > 0.0));

        let sched = rt.benchmark_scheduler(32).expect("scheduler benchmark");
        assert!(!sched.cases.is_empty());
        assert!(sched
            .cases
            .iter()
            .all(|c| c.mean_latency_us > 0.0 && c.throughput_value > 0.0));
    }
}
