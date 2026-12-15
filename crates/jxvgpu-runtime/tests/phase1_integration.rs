use jxvgpu_core::{RuntimeConfig, SimdTier};
use jxvgpu_device::{DeviceConfig, DeviceKind, ExecutionBackend, MemoryBacking};
use jxvgpu_runtime::{CheckStatus, JxVgpuRuntime};

#[test]
fn multi_device_partitioning_and_simd_ceiling_enforcement() {
    let config = RuntimeConfig {
        auto_create_default_device: false,
        ..RuntimeConfig::default()
    };
    let mut rt = JxVgpuRuntime::initialize(config).expect("runtime init");
    let logical = rt.host_capabilities().logical_cores;

    let d0 = rt
        .create_device(
            DeviceConfig::cpu()
                .with_label("inference-worker")
                .with_max_threads(1)
                .with_memory_budget_bytes(64 * 1024 * 1024)
                .with_simd_ceiling(SimdTier::Scalar),
        )
        .expect("create d0");

    let dev0 = rt.device_manager().get_device(&d0).expect("get d0");
    assert_eq!(dev0.capabilities().kind, DeviceKind::VirtualCpuCompute);
    assert_eq!(dev0.capabilities().backend, ExecutionBackend::NativeCpu);
    assert_eq!(
        dev0.capabilities().memory_backing,
        MemoryBacking::HostSystemRam
    );
    assert_eq!(dev0.capabilities().active_simd_ceiling, SimdTier::Scalar);
    assert!(!dev0.capabilities().is_physical_gpu);
    assert!(!dev0.capabilities().cuda_compatible);

    if logical >= 2 {
        let d1 = rt
            .create_device(
                DeviceConfig::cpu()
                    .with_label("tensor-worker")
                    .with_max_threads(1)
                    .with_memory_budget_bytes(64 * 1024 * 1024),
            )
            .expect("create d1");
        assert_eq!(rt.list_devices().len(), 2);
        rt.destroy_device(&d1).expect("destroy d1");
    }

    let report = rt.run_doctor();
    assert!(report.overall_ok);
    assert!(report
        .checks
        .iter()
        .any(|c| c.name == "virtual_memory_engine" && c.status == CheckStatus::Pass));
    assert!(report
        .checks
        .iter()
        .any(|c| c.name == "simd_kernel_dispatch" && c.status == CheckStatus::Pass));
}

#[test]
fn kernel_telemetry_records_real_dispatches_per_device() {
    let config = RuntimeConfig {
        auto_create_default_device: false,
        ..RuntimeConfig::default()
    };
    let mut rt = JxVgpuRuntime::initialize(config).expect("runtime init");
    let id = rt
        .create_device(
            DeviceConfig::cpu()
                .with_max_threads(2)
                .with_memory_budget_bytes(64 * 1024 * 1024),
        )
        .expect("create device");

    {
        let ctx = rt.device_runtime(&id).expect("ctx");
        assert_eq!(ctx.telemetry.snapshot().kernels_executed, 0);

        let n = 256usize;
        let a = vec![1.0f32; n];
        let b = vec![2.0f32; n];
        let mut out = vec![0.0f32; n];
        ctx.kernels.vec_add_f32(&a, &b, &mut out).expect("vec add");
        assert_eq!(ctx.telemetry.snapshot().kernels_executed, 1);

        let m = 64usize;
        let aa = vec![1.0f32; m * m];
        let mut c = vec![0.0f32; m * m];
        ctx.kernels
            .matmul_f32(&aa, &aa, &mut c, m, m, m)
            .expect("matmul");
        let after = ctx.telemetry.snapshot();
        assert_eq!(after.kernels_executed, 2);
        assert!(
            after.last_kernel_exec_us > 0,
            "measured execution time must be non-zero"
        );
        assert!(after.mean_kernel_exec_us > 0.0);

        // Failed dispatches are not counted as executed kernels.
        let bad = vec![1.0f32; 4];
        assert!(ctx.kernels.vec_add_f32(&bad, &bad, &mut out).is_err());
        assert_eq!(ctx.telemetry.snapshot().kernels_executed, 2);
    }

    // Counters are per device: a second device starts from zero.
    let id2 = rt
        .create_device(
            DeviceConfig::cpu()
                .with_max_threads(1)
                .with_memory_budget_bytes(64 * 1024 * 1024),
        )
        .expect("create second device");
    assert_eq!(
        rt.device_runtime(&id2)
            .expect("ctx2")
            .telemetry
            .snapshot()
            .kernels_executed,
        0
    );
}
