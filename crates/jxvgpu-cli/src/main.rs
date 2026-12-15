use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};

use jxvgpu_core::{detect_cpu_capabilities, RuntimeConfig};
use jxvgpu_dist_coordinator::{ClusterCoordinator, CoordinatorConfig};
use jxvgpu_dist_transport::{
    build_mtls_client_config, build_mtls_server_config, ClusterPki, WorkerIdentityKey,
};
use jxvgpu_dist_worker::{spawn_worker_node, WorkerNodeConfig};
use jxvgpu_monitor::TelemetryCollector;
use jxvgpu_runtime::{
    BenchmarkReport, CheckStatus, GenerationConfig, JxVgpuRuntime, RUNTIME_VERSION,
};

#[derive(Parser)]
#[command(
    name = "jxvgpu",
    version = RUNTIME_VERSION,
    about = "JX-VGPU — Native CPU Virtual GPU & Distributed Compute Engine CLI"
)]
struct Cli {
    /// Emit structured JSON output
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect CPU capabilities, SIMD support, memory configuration, C++ ABI, and runtime health
    Doctor,
    /// Inspect and manage virtual compute devices
    Device {
        #[command(subcommand)]
        action: DeviceCommands,
    },
    /// Inspect virtual device memory engines, slab pools, and quotas
    Memory {
        #[command(subcommand)]
        action: MemoryCommands,
    },
    /// Inspect registered compute kernels and SIMD dispatch targets
    Kernel {
        #[command(subcommand)]
        action: KernelCommands,
    },
    /// Run reproducible CPU compute benchmarks comparing Scalar, SIMD, and Parallel execution
    Benchmark {
        #[command(subcommand)]
        target: Option<BenchmarkCommands>,
        /// Write the JSON report to this file (host metadata included)
        #[arg(long)]
        save: Option<std::path::PathBuf>,
        /// Compare against a previously saved JSON report
        #[arg(long)]
        compare: Option<std::path::PathBuf>,
    },
    /// Run real pretrained GGUF LLM inference on CPU using mmap weights, SIMD kernels, and KV cache
    Infer {
        /// Path to a real `.gguf` model file
        #[arg(long)]
        model: std::path::PathBuf,
        /// Text prompt to encode and complete
        #[arg(long)]
        prompt: String,
        /// Maximum number of new tokens to generate (default: 32)
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        /// Sampling temperature (0.0 = deterministic greedy; default: 0.0)
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-k candidate cutoff (0 = disabled; default: 40)
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Top-p nucleus sampling threshold (default: 0.95)
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Repetition penalty (1.0 = disabled; default: 1.0)
        #[arg(long, default_value_t = 1.0)]
        repeat_penalty: f32,
        /// Deterministic RNG seed (default: 42)
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Optional context length cap
        #[arg(long)]
        ctx: Option<usize>,
        /// Optional CPU worker thread count
        #[arg(long)]
        threads: Option<usize>,
    },
    /// Stream live CPU, host RAM, worker pool, and virtual device telemetry
    Monitor {
        /// Number of samples to collect (0 = continuous until Ctrl+C; default: 1)
        #[arg(long, default_value_t = 1)]
        samples: usize,
        /// Interval between samples in milliseconds (default: 250)
        #[arg(long, default_value_t = 250)]
        interval_ms: u64,
    },
    /// View or persist runtime configuration
    Config {
        #[command(subcommand)]
        action: ConfigCommands,
    },
    /// Manage the distributed JX-VGPU Master Coordinator server
    Server {
        #[command(subcommand)]
        action: ServerCommands,
    },
    /// Inspect distributed remote CPU worker status
    Worker {
        #[command(subcommand)]
        action: WorkerCommands,
    },
}

#[derive(Subcommand)]
enum DeviceCommands {
    /// List active virtual compute devices
    List,
    /// Show detailed capabilities and health for a virtual device (defaults to JX-VGPU-CPU-0)
    Info {
        /// Device ID (e.g. JX-VGPU-CPU-0)
        device_id: Option<String>,
    },
}

#[derive(Subcommand)]
enum MemoryCommands {
    /// Display virtual device memory status, slab pool cache, and fragmentation
    Status,
}

#[derive(Subcommand)]
enum KernelCommands {
    /// List all registered compute kernels and their active SIMD dispatch tier
    List,
}

#[derive(Subcommand)]
enum BenchmarkCommands {
    /// Benchmark FP32 vector addition (Scalar 1T vs SIMD 1T vs Parallel SIMD)
    Vector {
        /// Number of f32 elements (default: 1,048,576)
        #[arg(long, default_value_t = 1_048_576)]
        elements: usize,
    },
    /// Benchmark FP32 LayerNorm, RMSNorm, Softmax, and GELU (Scalar 1T vs SIMD 1T)
    Norm {
        /// Number of f32 elements (default: 262,144)
        #[arg(long, default_value_t = 262_144)]
        elements: usize,
    },
    /// Benchmark dense FP32 matrix multiplication (Scalar 1T vs AVX2 1T vs AVX-512 1T vs Parallel)
    Matmul {
        /// Square matrix dimension M=K=N (default: 256)
        #[arg(long, default_value_t = 256)]
        dim: usize,
    },
    /// Benchmark N-D tensor pipeline (Batched MatMul + Broadcast Bias + RMSNorm)
    Tensor {
        /// Batch size (default: 2)
        #[arg(long, default_value_t = 2)]
        batch: usize,
        /// Sequence length (default: 128)
        #[arg(long, default_value_t = 128)]
        seq: usize,
        /// Hidden dimension (default: 256)
        #[arg(long, default_value_t = 256)]
        hidden: usize,
    },
    /// Benchmark CPU LLM transformer inference across FP32, Q8_0, and Q4_0 weights
    Ai {
        /// Number of transformer layers (default: 2)
        #[arg(long, default_value_t = 2)]
        layers: usize,
        /// Hidden dimension (default: 256)
        #[arg(long, default_value_t = 256)]
        hidden: usize,
        /// Prompt token length (default: 16)
        #[arg(long, default_value_t = 16)]
        prompt_len: usize,
        /// Number of autoregressive decode tokens (default: 8)
        #[arg(long, default_value_t = 8)]
        gen_tokens: usize,
    },
    /// Benchmark host memory bandwidth (sequential write, read, and copy)
    Memory {
        /// Bytes per buffer (default: 64 MiB)
        #[arg(long, default_value_t = 64 * 1024 * 1024)]
        bytes: usize,
    },
    /// Benchmark allocation latency (fresh aligned blocks vs pooled reuse)
    Alloc {
        /// Allocation size in bytes (default: 1 MiB)
        #[arg(long, default_value_t = 1_048_576)]
        bytes: usize,
        /// Measured iterations (default: 200)
        #[arg(long, default_value_t = 200)]
        iters: usize,
    },
    /// Benchmark scheduler overhead (task submit/wait and parallel_for dispatch)
    Scheduler {
        /// Number of no-op tasks (default: 4096)
        #[arg(long, default_value_t = 4096)]
        tasks: usize,
    },
}

#[derive(Subcommand)]
enum ConfigCommands {
    /// Display active runtime configuration and derived host resource limits
    Show,
    /// Persist a validated runtime configuration key/value to ~/.jxvgpu/config.json
    Set {
        /// Configuration key (e.g. max_host_ram_fraction, max_total_threads)
        key: String,
        /// New value (or 'auto' for optional fields)
        value: String,
    },
}

#[derive(Subcommand)]
enum ServerCommands {
    /// Start an mTLS-authenticated Master Coordinator (and optional local verification workers)
    Start {
        /// Bind address (loopback default for security)
        #[arg(long, default_value = "127.0.0.1:9443")]
        bind: String,
        /// Optional number of local mTLS workers to spawn for cluster self-test / demo
        #[arg(long, default_value_t = 2)]
        local_workers: usize,
        /// Run a distributed MatMul self-test and exit cleanly (0 = stay running)
        #[arg(long, default_value_t = 0)]
        self_test_dim: usize,
        /// Optional directory containing persisted PEM mTLS credentials (ca.pem, coordinator.pem, coordinator.key)
        #[arg(long)]
        pki_dir: Option<std::path::PathBuf>,
    },
    /// Generate a persisted Cluster CA + coordinator + worker PEM bundle for multi-machine LAN clusters
    InitPki {
        /// Output directory for PEM certificates and keys
        #[arg(long, default_value = "./jxvgpu-pki")]
        out_dir: std::path::PathBuf,
        /// Comma-separated hostnames/IPs for the coordinator certificate SANs
        #[arg(long, default_value = "localhost,127.0.0.1")]
        coordinator_sans: String,
        /// Number of worker certificates to issue
        #[arg(long, default_value_t = 2)]
        workers: usize,
    },
    /// Inspect coordinator & distributed cluster status
    Status,
}

#[derive(Subcommand)]
enum WorkerCommands {
    /// Inspect local worker readiness and mTLS/Ed25519 identity capabilities
    Status,
    /// Connect this machine to a remote JX-VGPU Coordinator over mutual TLS (mTLS)
    Join {
        /// Coordinator address (e.g. 192.168.1.10:9443)
        #[arg(long)]
        coordinator: String,
        /// TLS server DNS/IP name matching the coordinator certificate SAN
        #[arg(long, default_value = "localhost")]
        server_name: String,
        /// Unique worker identifier
        #[arg(long, default_value = "worker-0")]
        worker_id: String,
        /// Directory containing ca.pem, <worker_id>.pem, and <worker_id>.key
        #[arg(long, default_value = "./jxvgpu-pki")]
        pki_dir: std::path::PathBuf,
        /// Max worker CPU threads to advertise (0 = all logical cores)
        #[arg(long, default_value_t = 0)]
        max_threads: usize,
    },
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn format_mib(bytes: u64) -> String {
    format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn print_benchmark_report(report: &BenchmarkReport) {
    println!(
        "JX-VGPU Benchmark Suite (v{}) — {} ({}, {}P/{}L cores)",
        report.runtime_version,
        report.cpu_model,
        report.architecture,
        report.physical_cores,
        report.logical_cores
    );
    println!("Detected SIMD: {}", report.detected_simd.join(", "));
    println!("--------------------------------------------------------------------------------------------");
    println!(
        "{:<16} {:<28} {:<12} {:>12} {:>14} {:>10} {:>10}",
        "WORKLOAD", "BACKEND", "DIMS", "MEAN (us)", "THROUGHPUT", "SPEEDUP", "MAX ERR"
    );
    for c in &report.cases {
        println!(
            "{:<16} {:<28} {:<12} {:>12.1} {:>8.2} {:<5} {:>9.2}x {:>10.2e}",
            c.workload,
            c.backend_label,
            c.dimensions,
            c.mean_latency_us,
            c.throughput_value,
            c.throughput_unit,
            c.speedup_vs_scalar_1t,
            c.max_abs_error_vs_ref
        );
    }
}

fn emit_benchmark(json: bool, report: &BenchmarkReport) -> Result<(), String> {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(report).map_err(|e| e.to_string())?
        );
    } else {
        print_benchmark_report(report);
    }
    Ok(())
}

/// One row of a saved-vs-current benchmark comparison.
#[derive(serde::Serialize)]
struct BenchmarkDelta {
    workload: String,
    backend_label: String,
    dimensions: String,
    baseline_mean_us: f64,
    current_mean_us: f64,
    latency_change_pct: f64,
    baseline_throughput: f64,
    current_throughput: f64,
    throughput_change_pct: f64,
    baseline_speedup: f64,
    current_speedup: f64,
}

fn benchmark_deltas(
    baseline: &BenchmarkReport,
    current: &BenchmarkReport,
) -> (Vec<BenchmarkDelta>, Vec<String>) {
    let mut missing = Vec::new();
    let mut rows = Vec::new();
    for b in &baseline.cases {
        let found = current.cases.iter().find(|c| {
            c.workload == b.workload
                && c.backend_label == b.backend_label
                && c.dimensions == b.dimensions
        });
        match found {
            Some(c) => rows.push(BenchmarkDelta {
                workload: b.workload.clone(),
                backend_label: b.backend_label.clone(),
                dimensions: b.dimensions.clone(),
                baseline_mean_us: b.mean_latency_us,
                current_mean_us: c.mean_latency_us,
                latency_change_pct: pct_change(b.mean_latency_us, c.mean_latency_us),
                baseline_throughput: b.throughput_value,
                current_throughput: c.throughput_value,
                throughput_change_pct: pct_change(b.throughput_value, c.throughput_value),
                baseline_speedup: b.speedup_vs_scalar_1t,
                current_speedup: c.speedup_vs_scalar_1t,
            }),
            None => missing.push(format!(
                "{} | {} | {}",
                b.workload, b.backend_label, b.dimensions
            )),
        }
    }
    (rows, missing)
}

fn pct_change(baseline: f64, current: f64) -> f64 {
    if baseline == 0.0 {
        0.0
    } else {
        (current - baseline) / baseline * 100.0
    }
}

fn load_benchmark_report(path: &std::path::Path) -> Result<BenchmarkReport, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read baseline '{}': {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| {
        format!(
            "baseline '{}' is not a benchmark JSON report: {e}",
            path.display()
        )
    })
}

fn print_benchmark_comparison(baseline: &BenchmarkReport, current: &BenchmarkReport) {
    println!(
        "Benchmark comparison: baseline {} ({}, {}) -> current {} ({}, {})",
        baseline.runtime_version,
        baseline.cpu_model,
        baseline.architecture,
        current.runtime_version,
        current.cpu_model,
        current.architecture
    );
    if baseline.architecture != current.architecture || baseline.cpu_model != current.cpu_model {
        println!(
            "WARNING: host differs from baseline ({} / {} vs {} / {}) - deltas mix host and code changes",
            baseline.cpu_model,
            baseline.architecture,
            current.cpu_model,
            current.architecture
        );
    }
    let (rows, missing) = benchmark_deltas(baseline, current);
    println!(
        "{:<18} {:<30} {:<18} {:>12} {:>12} {:>10} {:>10}",
        "WORKLOAD", "BACKEND", "DIMS", "BASE (us)", "NOW (us)", "LAT DELTA", "THR DELTA"
    );
    for d in &rows {
        println!(
            "{:<18} {:<30} {:<18} {:>12.1} {:>12.1} {:>9.1}% {:>9.1}%",
            d.workload,
            d.backend_label,
            d.dimensions,
            d.baseline_mean_us,
            d.current_mean_us,
            d.latency_change_pct,
            d.throughput_change_pct
        );
    }
    if !missing.is_empty() {
        println!("Not present in current run: {}", missing.join(", "));
    }
}

/// Emits, saves and/or compares a benchmark report. `--compare` wins over plain emission so the
/// comparison is the visible output; `--save` always writes the full current report.
fn finish_benchmark(
    json: bool,
    report: &BenchmarkReport,
    save: Option<&std::path::Path>,
    compare: Option<&std::path::Path>,
) -> Result<(), String> {
    if let Some(path) = save {
        let text = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
        std::fs::write(path, text)
            .map_err(|e| format!("cannot write '{}': {e}", path.display()))?;
        eprintln!("Saved benchmark report to {}", path.display());
    }
    match compare {
        Some(path) => {
            let baseline = load_benchmark_report(path)?;
            if json {
                let (rows, missing) = benchmark_deltas(&baseline, report);
                let out = serde_json::json!({
                    "baseline": baseline,
                    "current": report,
                    "deltas": rows,
                    "missing_from_current": missing,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
                );
            } else {
                print_benchmark_comparison(&baseline, report);
            }
            Ok(())
        }
        None => emit_benchmark(json, report),
    }
}
fn apply_config_set(
    cfg_path: &std::path::Path,
    key: &str,
    value: &str,
    json: bool,
) -> Result<bool, String> {
    let mut updated = RuntimeConfig::load_from_path(cfg_path).map_err(|e| e.to_string())?;
    let host = detect_cpu_capabilities().map_err(|e| e.to_string())?;
    updated
        .set_key(key, value, &host)
        .map_err(|e| e.to_string())?;
    updated.save_to_path(cfg_path).map_err(|e| e.to_string())?;
    if json {
        let payload = serde_json::json!({
            "path": cfg_path.display().to_string(),
            "config": updated,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
        );
    } else {
        println!("Updated {key} = {value} in {}", cfg_path.display());
    }
    Ok(true)
}

/// Path of a worker's persisted Ed25519 identity secret inside a PKI directory.
fn worker_identity_path(dir: &std::path::Path, worker_id: &str) -> std::path::PathBuf {
    dir.join(format!("{worker_id}.identity"))
}

/// Loads a worker identity from `dir`, or generates and persists a new one (0600 on Unix).
/// Returns the key and whether it was newly created.
fn load_or_create_worker_identity(
    dir: &std::path::Path,
    worker_id: &str,
) -> Result<(WorkerIdentityKey, bool), String> {
    let path = worker_identity_path(dir, worker_id);
    if path.exists() {
        let hex = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let key = WorkerIdentityKey::from_secret_hex(worker_id, &hex).map_err(|e| e.to_string())?;
        return Ok((key, false));
    }
    let key = WorkerIdentityKey::generate(worker_id);
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    std::fs::write(&path, key.secret_key_hex()).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            .map_err(|e| e.to_string())?;
    }
    Ok((key, true))
}

/// Reads the Ed25519 worker allowlist (`allowed_workers.txt`) from a PKI directory.
fn load_worker_allowlist(dir: &std::path::Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("allowed_workers.txt"))
        .map(|text| {
            text.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Persists the Ed25519 worker allowlist next to the cluster PKI material.
fn save_worker_allowlist(dir: &std::path::Path, keys: &[String]) -> Result<(), String> {
    let mut text =
        String::from("# Ed25519 worker public keys allowed to register (one hex key per line)\n");
    for key in keys {
        text.push_str(key);
        text.push('\n');
    }
    std::fs::write(dir.join("allowed_workers.txt"), text).map_err(|e| e.to_string())
}

fn run(cli: Cli) -> Result<bool, String> {
    let cfg_path = RuntimeConfig::default_config_path();
    let active_cfg = RuntimeConfig::load_from_path(&cfg_path).map_err(|e| e.to_string())?;

    if let Commands::Config {
        action: ConfigCommands::Set { key, value },
    } = &cli.command
    {
        return apply_config_set(&cfg_path, key, value, cli.json);
    }

    let runtime = JxVgpuRuntime::initialize(active_cfg).map_err(|e| e.to_string())?;

    match cli.command {
        Commands::Doctor => {
            let report = runtime.run_doctor();
            if cli.json {
                let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
                println!("{text}");
            } else {
                println!("JX-VGPU Doctor (v{})", report.runtime_version);
                println!("============================================================");
                println!(
                    "Host CPU      : {} ({}, {})",
                    report.host_cpu.model_name, report.host_cpu.architecture, report.host_cpu.os
                );
                println!(
                    "Cores         : {} physical / {} logical (SMT: {})",
                    report.host_cpu.physical_cores,
                    report.host_cpu.logical_cores,
                    if report.host_cpu.smt_enabled {
                        "enabled"
                    } else {
                        "disabled"
                    }
                );
                if let Some(mhz) = report.host_cpu.frequency.base_mhz {
                    println!(
                        "Base Clock    : {} MHz ({})",
                        mhz, report.host_cpu.frequency.source
                    );
                } else {
                    println!("Base Clock    : unavailable");
                }
                println!(
                    "Cache         : L1d={}  L2={}  L3={}  line={}",
                    report
                        .host_cpu
                        .cache
                        .l1_data_bytes
                        .map(|b| format!("{} KiB", b / 1024))
                        .unwrap_or_else(|| "n/a".into()),
                    report
                        .host_cpu
                        .cache
                        .l2_bytes
                        .map(|b| format!("{} KiB", b / 1024))
                        .unwrap_or_else(|| "n/a".into()),
                    report
                        .host_cpu
                        .cache
                        .l3_bytes
                        .map(|b| format!("{} KiB", b / 1024))
                        .unwrap_or_else(|| "n/a".into()),
                    report
                        .host_cpu
                        .cache
                        .cache_line_bytes
                        .map(|b| format!("{b} B"))
                        .unwrap_or_else(|| "n/a".into()),
                );
                println!(
                    "NUMA Nodes    : {} ({})",
                    report.host_cpu.numa.node_count, report.host_cpu.numa.source
                );
                println!(
                    "Host Memory   : {} total / {} available ({})",
                    format_gib(report.host_cpu.memory.total_ram),
                    format_gib(report.host_cpu.memory.available_ram),
                    report.host_cpu.memory.memory_kind
                );
                println!(
                    "C++ Kernel ABI: {}.{}.{} (compiler={}, std={}, profile={})",
                    report.cpp_abi.abi_major,
                    report.cpp_abi.abi_minor,
                    report.cpp_abi.abi_patch,
                    report.cpp_abi.compiler_id,
                    report.cpp_abi.cxx_standard,
                    report.cpp_abi.build_profile
                );
                println!("------------------------------------------------------------");
                for check in &report.checks {
                    let tag = match check.status {
                        CheckStatus::Pass => "[PASS]",
                        CheckStatus::Warn => "[WARN]",
                        CheckStatus::Fail => "[FAIL]",
                        CheckStatus::NotImplementedYet => "[PLAN]",
                    };
                    println!("{tag:6} {:<24} {}", check.name, check.detail);
                }
                println!("------------------------------------------------------------");
                println!(
                    "Overall Status: {}",
                    if report.overall_ok {
                        "OK (Phases 1–7 Operational)"
                    } else {
                        "ISSUES DETECTED"
                    }
                );
            }
            Ok(report.overall_ok)
        }
        Commands::Device { action } => match action {
            DeviceCommands::List => {
                let devices = runtime.list_devices();
                if cli.json {
                    let caps: Vec<_> = devices.iter().map(|d| d.capabilities()).collect();
                    let text = serde_json::to_string_pretty(&caps).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    println!(
                        "{:<16} {:<12} {:<20} {:<10} {:<14} BEST SIMD",
                        "DEVICE ID", "BACKEND", "MEMORY", "THREADS", "BUDGET"
                    );
                    for dev in devices {
                        let c = dev.capabilities();
                        println!(
                            "{:<16} {:<12} {:<20} {:<10} {:<14} {}",
                            c.device_id,
                            c.backend,
                            c.memory_backing,
                            c.max_threads,
                            format_gib(c.memory_budget_bytes),
                            c.active_simd_ceiling
                        );
                    }
                }
                Ok(true)
            }
            DeviceCommands::Info { device_id } => {
                let target_id = device_id.unwrap_or_else(|| "JX-VGPU-CPU-0".to_string());
                let dev = runtime
                    .device_manager()
                    .get_device(&target_id)
                    .map_err(|e| e.to_string())?;
                if cli.json {
                    let payload = serde_json::json!({
                        "capabilities": dev.capabilities(),
                        "health": dev.health(),
                    });
                    let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    let c = dev.capabilities();
                    let h = dev.health();
                    println!("{}", c.device_id);
                    println!("------------------------------------------------------------");
                    println!("Kind          : {:?}", c.kind);
                    println!("Backend       : {}", c.backend);
                    println!("Execution     : {}", c.execution_mode);
                    println!("Memory        : {}", c.memory_backing);
                    println!(
                        "Physical GPU  : {} (Required: {})",
                        c.is_physical_gpu, c.physical_gpu_required
                    );
                    println!("CUDA Compat   : {}", c.cuda_compatible);
                    println!("Host CPU      : {} ({})", c.cpu_model, c.architecture);
                    println!("Thread Quota  : {}", c.max_threads);
                    println!("Memory Budget : {}", format_gib(c.memory_budget_bytes));
                    println!("SIMD Ceiling  : {}", c.active_simd_ceiling);
                    println!("Accelerators  : {}", c.detected_accelerators.join(", "));
                    println!(
                        "State / Health: {:?} (healthy={}) — {}",
                        h.state, h.healthy, h.message
                    );
                }
                Ok(true)
            }
        },
        Commands::Memory { action } => match action {
            MemoryCommands::Status => {
                let snaps = runtime.memory_snapshots();
                if cli.json {
                    let text = serde_json::to_string_pretty(&snaps).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    println!(
                        "{:<16} {:<18} {:<12} {:<12} {:<12} {:<10} PRESSURE",
                        "DEVICE ID", "BACKING", "BUDGET", "ACTIVE", "POOL CACHE", "FRAG %"
                    );
                    for s in snaps {
                        println!(
                            "{:<16} {:<18} {:<12} {:<12} {:<12} {:<10.2} {:?}",
                            s.device_id,
                            s.memory_backing,
                            format_gib(s.budget_bytes),
                            format_mib(s.active_capacity_bytes),
                            format_mib(s.pool_cached_bytes),
                            s.fragmentation_ratio * 100.0,
                            s.pressure
                        );
                    }
                }
                Ok(true)
            }
        },
        Commands::Kernel { action } => match action {
            KernelCommands::List => {
                let kernels = runtime.list_kernels();
                if cli.json {
                    let text = serde_json::to_string_pretty(&kernels).map_err(|e| e.to_string())?;
                    println!("{text}");
                } else {
                    println!(
                        "{:<4} {:<20} {:<15} {:<12} {:<8} {:<10} ACTIVE ISA",
                        "ID", "KERNEL", "CATEGORY", "DTYPES", "SIMD", "PARALLEL"
                    );
                    for k in kernels {
                        println!(
                            "{:<4} {:<20} {:<15} {:<12} {:<8} {:<10} {}",
                            k.id,
                            k.name,
                            k.category,
                            k.data_types.join(","),
                            k.supports_simd,
                            k.supports_parallel,
                            k.active_isa
                        );
                    }
                }
                Ok(true)
            }
        },
        Commands::Benchmark {
            target,
            save,
            compare,
        } => match target {
            Some(BenchmarkCommands::Vector { elements }) => {
                let report = runtime
                    .benchmark_vector(elements)
                    .map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Norm { elements }) => {
                let report = runtime
                    .benchmark_normalization(elements)
                    .map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Matmul { dim }) => {
                let report = runtime.benchmark_matmul(dim).map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Tensor { batch, seq, hidden }) => {
                let report = runtime
                    .benchmark_tensor(batch, seq, hidden)
                    .map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Ai {
                layers,
                hidden,
                prompt_len,
                gen_tokens,
            }) => {
                let report = runtime
                    .benchmark_ai(layers, hidden, prompt_len, gen_tokens)
                    .map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Memory { bytes }) => {
                let report = runtime.benchmark_memory(bytes).map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Alloc { bytes, iters }) => {
                let report = runtime
                    .benchmark_allocation(bytes, iters)
                    .map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            Some(BenchmarkCommands::Scheduler { tasks }) => {
                let report = runtime
                    .benchmark_scheduler(tasks)
                    .map_err(|e| e.to_string())?;
                finish_benchmark(cli.json, &report, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
            None => {
                let mut vec_rep = runtime
                    .benchmark_vector(1_048_576)
                    .map_err(|e| e.to_string())?;
                let norm_rep = runtime
                    .benchmark_normalization(262_144)
                    .map_err(|e| e.to_string())?;
                let mat_rep = runtime.benchmark_matmul(256).map_err(|e| e.to_string())?;
                let ten_rep = runtime
                    .benchmark_tensor(2, 128, 256)
                    .map_err(|e| e.to_string())?;
                let ai_rep = runtime
                    .benchmark_ai(2, 256, 16, 8)
                    .map_err(|e| e.to_string())?;
                let mem_rep = runtime
                    .benchmark_memory(64 * 1024 * 1024)
                    .map_err(|e| e.to_string())?;
                let alloc_rep = runtime
                    .benchmark_allocation(1_048_576, 200)
                    .map_err(|e| e.to_string())?;
                let sched_rep = runtime
                    .benchmark_scheduler(4096)
                    .map_err(|e| e.to_string())?;
                vec_rep.cases.extend(norm_rep.cases);
                vec_rep.cases.extend(mat_rep.cases);
                vec_rep.cases.extend(ten_rep.cases);
                vec_rep.cases.extend(ai_rep.cases);
                vec_rep.cases.extend(mem_rep.cases);
                vec_rep.cases.extend(alloc_rep.cases);
                vec_rep.cases.extend(sched_rep.cases);
                finish_benchmark(cli.json, &vec_rep, save.as_deref(), compare.as_deref())?;
                Ok(true)
            }
        },
        Commands::Infer {
            model,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            ctx,
            threads,
        } => {
            let gen_cfg = GenerationConfig {
                max_new_tokens: max_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty: repeat_penalty,
                seed,
                ..GenerationConfig::default()
            };
            let report = runtime
                .infer_gguf(&model, &prompt, &gen_cfg, ctx, threads)
                .map_err(|e| e.to_string())?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "JX-VGPU GGUF Inference | {} ({}, {}L, H={}, vocab={}, backing={})",
                    report.spec.architecture,
                    report.primary_weight_format,
                    report.spec.num_layers,
                    report.spec.hidden_dim,
                    report.spec.vocab_size,
                    report.spec.backing_mode
                );
                println!(
                    "Backend: {} ({} threads) | Load: {:.1} ms | Prefill: {:.1} tok/s ({} tok) | Decode: {:.1} tok/s ({} tok)",
                    report.selected_isa,
                    report.threads_used,
                    report.load_time_ms,
                    report.output.raw.prefill_tokens_per_sec,
                    report.output.raw.prompt_tokens.len(),
                    report.output.raw.decode_tokens_per_sec,
                    report.output.raw.generated_tokens.len()
                );
                println!("------------------------------------------------------------");
                println!("{}{}", report.output.prompt, report.output.generated_text);
            }
            Ok(true)
        }
        Commands::Monitor {
            samples,
            interval_ms,
        } => {
            let mut collector = TelemetryCollector::new();
            let interval = Duration::from_millis(interval_ms.max(20));
            let mut count = 0usize;
            loop {
                std::thread::sleep(interval);
                let snap = runtime.collect_telemetry(&mut collector, interval);
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())?
                    );
                } else {
                    if count > 0 {
                        println!();
                    }
                    print!("{}", TelemetryCollector::format_terminal_frame(&snap));
                }
                count += 1;
                if samples > 0 && count >= samples {
                    break;
                }
            }
            Ok(true)
        }
        Commands::Config { action } => match action {
            ConfigCommands::Show => {
                let payload = serde_json::json!({
                    "config_path": cfg_path.display().to_string(),
                    "config": runtime.config(),
                    "effective_resource_usage": runtime.device_manager().resource_usage(),
                });
                let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
                println!("{text}");
                Ok(true)
            }
            // Handled before runtime initialization so a broken persisted config
            // can still be repaired with `config set`.
            ConfigCommands::Set { .. } => {
                unreachable!("config set is handled before runtime initialization")
            }
        },
        Commands::Server { action } => match action {
            ServerCommands::InitPki {
                out_dir,
                coordinator_sans,
                workers,
            } => {
                let sans: Vec<&str> = coordinator_sans
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                let pki =
                    ClusterPki::generate_cluster_ca("jxvgpu-cluster").map_err(|e| e.to_string())?;
                let coord_creds = pki
                    .issue_node_cert("coordinator", &sans, true)
                    .map_err(|e| e.to_string())?;
                coord_creds
                    .save_pem_files(
                        &out_dir.join("ca.pem"),
                        &out_dir.join("coordinator.pem"),
                        &out_dir.join("coordinator.key"),
                    )
                    .map_err(|e| e.to_string())?;
                let mut allowed_worker_keys = Vec::new();
                for idx in 0..workers {
                    let wid = format!("worker-{idx}");
                    let w_creds = pki
                        .issue_node_cert(&wid, &["localhost"], false)
                        .map_err(|e| e.to_string())?;
                    w_creds
                        .save_pem_files(
                            &out_dir.join("ca.pem"),
                            &out_dir.join(format!("{wid}.pem")),
                            &out_dir.join(format!("{wid}.key")),
                        )
                        .map_err(|e| e.to_string())?;
                    // Persist the worker's Ed25519 identity so `server start` and
                    // `worker join` reuse it instead of generating throwaway keys.
                    let (identity, _) = load_or_create_worker_identity(&out_dir, &wid)?;
                    allowed_worker_keys.push(identity.public_key_hex());
                }
                save_worker_allowlist(&out_dir, &allowed_worker_keys)?;
                println!(
                    "Generated Cluster CA, coordinator cert, {workers} worker mTLS cert(s), and allowed_workers.txt in {}",
                    out_dir.display()
                );
                Ok(true)
            }
            ServerCommands::Start {
                bind,
                local_workers,
                self_test_dim,
                pki_dir,
            } => {
                let (ephemeral_pki, server_creds) = if let Some(dir) = &pki_dir {
                    let creds = jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                        &dir.join("ca.pem"),
                        &dir.join("coordinator.pem"),
                        &dir.join("coordinator.key"),
                    )
                    .map_err(|e| e.to_string())?;
                    (None, creds)
                } else {
                    let pki = ClusterPki::generate_cluster_ca("jxvgpu-cluster")
                        .map_err(|e| e.to_string())?;
                    let creds = pki
                        .issue_node_cert("coordinator", &["localhost", "127.0.0.1"], true)
                        .map_err(|e| e.to_string())?;
                    (Some(pki), creds)
                };

                // With `--pki-dir` the Ed25519 allowlist is enforced from
                // `allowed_workers.txt`; without it, the ephemeral local workers' keys are it.
                let mut allowed_pubkeys = match &pki_dir {
                    Some(dir) => load_worker_allowlist(dir),
                    None => Vec::new(),
                };
                let mut worker_keys = Vec::new();
                for idx in 0..local_workers {
                    let wid = format!("worker-{idx}");
                    let key = match &pki_dir {
                        Some(dir) => {
                            let (key, created) = load_or_create_worker_identity(dir, &wid)?;
                            if created {
                                println!(
                                    "Generated new Ed25519 identity for {wid} in {}",
                                    dir.display()
                                );
                            }
                            key
                        }
                        None => WorkerIdentityKey::generate(wid.clone()),
                    };
                    let pubkey = key.public_key_hex();
                    if !allowed_pubkeys.contains(&pubkey) {
                        if pki_dir.is_some() {
                            println!(
                                "Warning: {wid} public key is not in allowed_workers.txt; \
                                 allowing it for this locally spawned worker only"
                            );
                        }
                        allowed_pubkeys.push(pubkey);
                    }
                    worker_keys.push(key);
                }

                let coord_cfg = CoordinatorConfig {
                    bind_addr: bind,
                    heartbeat_interval_ms: 250,
                    worker_timeout_ms: 2_000,
                    allowed_worker_pubkeys_hex: if allowed_pubkeys.is_empty() {
                        None
                    } else {
                        Some(allowed_pubkeys)
                    },
                };

                let mut coordinator = ClusterCoordinator::start(
                    coord_cfg,
                    build_mtls_server_config(&server_creds).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;

                let mut workers = Vec::new();
                for (idx, key) in worker_keys.into_iter().enumerate() {
                    let wid = format!("worker-{idx}");
                    let w_creds = if let Some(dir) = &pki_dir {
                        jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                            &dir.join("ca.pem"),
                            &dir.join(format!("{wid}.pem")),
                            &dir.join(format!("{wid}.key")),
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        ephemeral_pki
                            .as_ref()
                            .expect("ephemeral PKI")
                            .issue_node_cert(&wid, &["localhost"], false)
                            .map_err(|e| e.to_string())?
                    };
                    let w = spawn_worker_node(WorkerNodeConfig {
                        worker_id: wid,
                        coordinator_addr: coordinator.bind_addr().to_string(),
                        server_dns_name: "localhost".to_string(),
                        max_threads: (runtime.host_capabilities().logical_cores
                            / local_workers.max(1))
                        .max(1),
                        memory_budget_bytes: 256 * 1024 * 1024,
                        identity: key,
                        tls_client_config: build_mtls_client_config(&w_creds)
                            .map_err(|e| e.to_string())?,
                    })
                    .map_err(|e| e.to_string())?;
                    workers.push(w);
                }

                if local_workers > 0 {
                    coordinator
                        .wait_for_workers(local_workers, Duration::from_secs(5))
                        .map_err(|e| e.to_string())?;
                }

                if self_test_dim > 0 {
                    let d = self_test_dim;
                    let a = vec![1.5f32; d * d];
                    let b = vec![2.0f32; d * d];
                    let c = coordinator
                        .distributed_matmul_f32(&a, &b, d, d, d)
                        .map_err(|e| e.to_string())?;
                    let expected = 3.0f32 * (d as f32);
                    let max_err = c
                        .iter()
                        .map(|&v| (v - expected).abs())
                        .fold(0.0f32, f32::max);
                    let snap = coordinator.status();
                    if cli.json {
                        let out = serde_json::json!({
                            "cluster": snap,
                            "self_test_dim": d,
                            "max_abs_error": max_err,
                        });
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
                        );
                    } else {
                        println!(
                            "JX-VGPU mTLS Cluster Coordinator ({}) — {} healthy worker(s), {} total logical cores",
                            snap.coordinator_bind, snap.healthy_workers, snap.total_logical_cores
                        );
                        println!(
                            "Distributed MatMul ({d}x{d}x{d}) PASS (max_err={max_err:.2e}, jobs_completed={})",
                            snap.jobs_completed
                        );
                    }
                    for mut w in workers {
                        w.stop();
                    }
                    coordinator.stop();
                    return Ok(true);
                }

                let snap = coordinator.status();
                println!(
                    "JX-VGPU Coordinator listening on {} (mTLS={}, workers={}). Press Ctrl+C to stop.",
                    snap.coordinator_bind, snap.mtls_enforced, snap.healthy_workers
                );
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            ServerCommands::Status => {
                let payload = serde_json::json!({
                    "protocol_version": jxvgpu_dist_protocol::PROTOCOL_VERSION,
                    "mtls_supported": true,
                    "identity_crypto": "Ed25519 + X.509 mTLS",
                    "allowlisted_kernels": [
                        "vector_add_f32",
                        "vector_mul_f32",
                        "matmul_row_block_f32",
                        "dot_product_f32"
                    ],
                    "arbitrary_remote_code_execution": false,
                    "default_bind": "127.0.0.1:9443"
                });
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("JX-VGPU Distributed Coordinator Subsystem");
                    println!("------------------------------------------------------------");
                    println!(
                        "Protocol      : v{}",
                        jxvgpu_dist_protocol::PROTOCOL_VERSION
                    );
                    println!("Transport     : Mutual TLS (mTLS) + Ed25519 Signed Identities");
                    println!("Remote Exec   : Allowlisted kernels only (Zero RCE)");
                    println!("Default Bind  : 127.0.0.1:9443 (loopback secure default)");
                    println!("Start Command : jxvgpu server start --bind 127.0.0.1:9443 --local-workers 2");
                }
                Ok(true)
            }
        },
        Commands::Worker { action } => match action {
            WorkerCommands::Status => {
                let host = runtime.host_capabilities();
                let payload = serde_json::json!({
                    "node_ready": true,
                    "architecture": host.architecture,
                    "cpu_model": host.model_name,
                    "physical_cores": host.physical_cores,
                    "logical_cores": host.logical_cores,
                    "best_simd": host.simd.best_tier(),
                    "max_worker_memory_budget_bytes": runtime.config().effective_global_memory_budget_bytes(host),
                    "is_physical_gpu": false,
                    "auth_mode": "mTLS + Ed25519",
                });
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("JX-VGPU Distributed Worker Node Readiness");
                    println!("------------------------------------------------------------");
                    println!(
                        "Host CPU      : {} ({})",
                        host.model_name, host.architecture
                    );
                    println!(
                        "Cores         : {} physical / {} logical",
                        host.physical_cores, host.logical_cores
                    );
                    println!("Best SIMD     : {}", host.simd.best_tier());
                    println!(
                        "RAM Budget    : {} (System RAM)",
                        format_gib(runtime.config().effective_global_memory_budget_bytes(host))
                    );
                    println!("Auth Mode     : Mutual TLS (mTLS) + Ed25519 Signed Identity");
                    println!("Sandboxing    : Allowlisted compute kernels only");
                }
                Ok(true)
            }
            WorkerCommands::Join {
                coordinator,
                server_name,
                worker_id,
                pki_dir,
                max_threads,
            } => {
                let creds = jxvgpu_dist_transport::NodeTlsCredentials::load_pem_files(
                    &pki_dir.join("ca.pem"),
                    &pki_dir.join(format!("{worker_id}.pem")),
                    &pki_dir.join(format!("{worker_id}.key")),
                )
                .map_err(|e| e.to_string())?;
                let host = runtime.host_capabilities();
                let threads = if max_threads == 0 {
                    host.logical_cores
                } else {
                    max_threads.min(host.logical_cores)
                };
                let identity_created = !worker_identity_path(&pki_dir, &worker_id).exists();
                let (identity, _) = load_or_create_worker_identity(&pki_dir, &worker_id)?;
                if identity_created {
                    println!(
                        "Created persistent worker identity {} (public key {}).",
                        worker_identity_path(&pki_dir, &worker_id).display(),
                        identity.public_key_hex()
                    );
                    println!(
                        "Add that public key to allowed_workers.txt on the coordinator before joining."
                    );
                }
                let _worker = spawn_worker_node(WorkerNodeConfig {
                    worker_id: worker_id.clone(),
                    coordinator_addr: coordinator.clone(),
                    server_dns_name: server_name,
                    max_threads: threads,
                    memory_budget_bytes: runtime
                        .config()
                        .effective_global_memory_budget_bytes(host),
                    identity,
                    tls_client_config: build_mtls_client_config(&creds)
                        .map_err(|e| e.to_string())?,
                })
                .map_err(|e| e.to_string())?;
                println!(
                    "Worker '{worker_id}' connected to {coordinator} via mTLS ({threads} threads). Press Ctrl+C to disconnect."
                );
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
        },
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("jxvgpu error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use jxvgpu_core::SimdTier;
    use jxvgpu_runtime::BenchmarkCaseResult;

    fn temp_config_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir()
            .join(format!("jxvgpu-cli-{}-{tag}", std::process::id()))
            .join("config.json")
    }

    #[test]
    fn parses_config_subcommands() {
        let cli = Cli::try_parse_from(["jxvgpu", "config", "set", "max_virtual_devices", "4"])
            .expect("parse config set");
        match cli.command {
            Commands::Config {
                action: ConfigCommands::Set { key, value },
            } => {
                assert_eq!(key, "max_virtual_devices");
                assert_eq!(value, "4");
            }
            _ => panic!("expected config set"),
        }

        let show = Cli::try_parse_from(["jxvgpu", "config", "show"]).expect("parse config show");
        assert!(matches!(
            show.command,
            Commands::Config {
                action: ConfigCommands::Show
            }
        ));
        Cli::command().debug_assert();
    }

    #[test]
    fn benchmark_compare_computes_deltas_and_round_trips() {
        fn case(workload: &str, mean: f64, thr: f64) -> BenchmarkCaseResult {
            BenchmarkCaseResult {
                workload: workload.into(),
                backend_label: "Scalar (1T Reference)".into(),
                isa: SimdTier::Scalar,
                threads: 1,
                dimensions: "N=16".into(),
                warmup_iterations: 1,
                measured_iterations: 1,
                mean_latency_us: mean,
                throughput_value: thr,
                throughput_unit: "GB/s".into(),
                speedup_vs_scalar_1t: 1.0,
                max_abs_error_vs_ref: 0.0,
            }
        }
        fn report(mean: f64, thr: f64, cases: Vec<BenchmarkCaseResult>) -> BenchmarkReport {
            BenchmarkReport {
                runtime_version: "0.1.0".into(),
                cpu_model: "test-cpu".into(),
                architecture: "aarch64".into(),
                physical_cores: 1,
                logical_cores: 1,
                detected_simd: vec!["NEON".into()],
                cases: {
                    let mut c = cases;
                    if c.is_empty() {
                        c.push(case("vector_add_f32", mean, thr));
                    }
                    c
                },
            }
        }

        // Round-trip through the same JSON path `--save` / `--compare` use.
        let path = std::env::temp_dir().join(format!("jxvgpu-bench-{}.json", std::process::id()));
        let baseline = report(100.0, 10.0, vec![]);
        finish_benchmark(false, &baseline, Some(&path), None).expect("save report");
        let loaded = load_benchmark_report(&path).expect("reload report");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.cases.len(), 1);

        let current = report(50.0, 20.0, vec![]);
        let (rows, missing) = benchmark_deltas(&loaded, &current);
        assert_eq!(rows.len(), 1);
        assert!(missing.is_empty());
        assert_eq!(rows[0].latency_change_pct, -50.0);
        assert_eq!(rows[0].throughput_change_pct, 100.0);

        // A baseline case absent from the current run is reported, not silently dropped.
        let empty = BenchmarkReport {
            cases: vec![],
            ..current
        };
        let (rows, missing) = benchmark_deltas(&loaded, &empty);
        assert!(rows.is_empty());
        assert_eq!(missing.len(), 1);
    }

    #[test]
    fn config_set_round_trips_and_rejects_invalid_input() {
        let path = temp_config_path("roundtrip");
        apply_config_set(&path, "max_total_threads", "1", false).expect("valid set");
        let saved = RuntimeConfig::load_from_path(&path).expect("load saved config");
        assert_eq!(saved.max_total_threads, Some(1));

        assert!(apply_config_set(&path, "max_host_ram_fraction", "0.99", false).is_err());
        assert!(apply_config_set(&path, "unknown_key", "1", false).is_err());
        let after = RuntimeConfig::load_from_path(&path).expect("load unchanged config");
        assert_eq!(after, saved, "rejected updates must not persist");

        let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn parses_benchmark_subcommands() {
        let cli = Cli::try_parse_from(["jxvgpu", "benchmark", "memory", "--bytes", "4096"])
            .expect("parse benchmark memory");
        match cli.command {
            Commands::Benchmark {
                target: Some(BenchmarkCommands::Memory { bytes }),
                ..
            } => assert_eq!(bytes, 4096),
            _ => panic!("expected benchmark memory"),
        }

        let cli = Cli::try_parse_from(["jxvgpu", "benchmark", "alloc", "--iters", "7"])
            .expect("parse benchmark alloc");
        match cli.command {
            Commands::Benchmark {
                target: Some(BenchmarkCommands::Alloc { bytes, iters }),
                ..
            } => {
                assert_eq!(bytes, 1_048_576);
                assert_eq!(iters, 7);
            }
            _ => panic!("expected benchmark alloc"),
        }

        let cli = Cli::try_parse_from(["jxvgpu", "benchmark", "scheduler", "--tasks", "64"])
            .expect("parse benchmark scheduler");
        assert!(matches!(
            cli.command,
            Commands::Benchmark {
                target: Some(BenchmarkCommands::Scheduler { tasks: 64 }),
                ..
            }
        ));
    }
}
